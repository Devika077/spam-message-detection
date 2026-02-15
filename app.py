from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# Read the spam dataset (TAB separated)
data = pd.read_csv(
    "spam.csv",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="latin-1"
)

# Convert labels to numbers
data["label"] = data["label"].map({"ham": 0, "spam": 1})

# Train the model
cv = CountVectorizer()
X = cv.fit_transform(data["message"])
y = data["label"]

model = MultinomialNB()
model.fit(X, y)

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        msg = request.form["message"]
        msg_vector = cv.transform([msg])
        prediction = model.predict(msg_vector)

        if prediction[0] == 1:
            result = "SPAM MESSAGE ❌"
        else:
            result = "NOT SPAM ✅"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
