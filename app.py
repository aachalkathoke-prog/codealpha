from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

# Create static folder
os.makedirs("static", exist_ok=True)

# Load trained model
model = tf.keras.models.load_model("models/character_model.h5")


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":

        if "image" not in request.files:
            return render_template("index.html", prediction=None)

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html", prediction=None)

        filepath = os.path.join("static", file.filename)
        file.save(filepath)

        try:
            # Preprocess image
            img = Image.open(filepath).convert("L")
            img = img.resize((28, 28))

            img = np.array(img)
            img = 255 - img
            img = img / 255.0
            img = img.reshape(1, 28, 28, 1)

            prediction = np.argmax(model.predict(img), axis=1)[0]

        except Exception as e:
            return f"Error: {e}"

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)