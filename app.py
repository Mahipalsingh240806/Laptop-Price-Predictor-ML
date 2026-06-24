from flask import Flask, render_template, request
import joblib
import numpy as np
import traceback

print("APP STARTED SUCCESSFULLY")

app = Flask(__name__)

# =========================
# Load Model
# =========================

model = joblib.load("model.pkl")

# =========================
# Load Encoders
# =========================

company_encoder = joblib.load("company_encoder.pkl")
typename_encoder = joblib.load("typename_encoder.pkl")
screen_encoder = joblib.load("screen_encoder.pkl")
cpu_encoder = joblib.load("cpu_encoder.pkl")
memory_encoder = joblib.load("memory_encoder.pkl")
gpu_encoder = joblib.load("gpu_encoder.pkl")
opsys_encoder = joblib.load("opsys_encoder.pkl")


# =========================
# Home Page
# =========================

@app.route("/")
def home():
    return render_template(
        "index.html",

        companies=company_encoder.classes_,
        types=typename_encoder.classes_,
        screens=screen_encoder.classes_,
        cpus=cpu_encoder.classes_,
        memories=memory_encoder.classes_,
        gpus=gpu_encoder.classes_,
        opsys=opsys_encoder.classes_,

        prediction=None
    )


# =========================
# Prediction Route
# =========================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        print("\n========== FORM DATA ==========")
        print(request.form)

        company = company_encoder.transform(
            [request.form["company"]]
        )[0]

        typename = typename_encoder.transform(
            [request.form["typename"]]
        )[0]

        inches = float(request.form["inches"])

        screen = screen_encoder.transform(
            [request.form["screen"]]
        )[0]

        cpu = cpu_encoder.transform(
            [request.form["cpu"]]
        )[0]

        # RAM numeric hai
        ram = int(request.form["ram"])

        memory = memory_encoder.transform(
            [request.form["memory"]]
        )[0]

        gpu = gpu_encoder.transform(
            [request.form["gpu"]]
        )[0]

        opsys = opsys_encoder.transform(
            [request.form["opsys"]]
        )[0]

        weight = float(request.form["weight"])

        features = np.array([[
            company,
            typename,
            inches,
            screen,
            cpu,
            ram,
            memory,
            gpu,
            opsys,
            weight
        ]])

        print("\n========== FEATURES ==========")
        print(features)

        prediction = model.predict(features)[0]

        print("\n========== PREDICTION ==========")
        print(prediction)

        return render_template(
            "index.html",

            prediction=round(float(prediction), 2),

            companies=company_encoder.classes_,
            types=typename_encoder.classes_,
            screens=screen_encoder.classes_,
            cpus=cpu_encoder.classes_,
            memories=memory_encoder.classes_,
            gpus=gpu_encoder.classes_,
            opsys=opsys_encoder.classes_,

            selected_company=request.form["company"],
            selected_typename=request.form["typename"],
            selected_inches=request.form["inches"],
            selected_screen=request.form["screen"],
            selected_cpu=request.form["cpu"],
            selected_ram=request.form["ram"],
            selected_memory=request.form["memory"],
            selected_gpu=request.form["gpu"],
            selected_opsys=request.form["opsys"],
            selected_weight=request.form["weight"]
        )

    except Exception as e:

        print("\n========== ERROR ==========")
        traceback.print_exc()

        return f"""
        <h2>Error Found</h2>
        <pre>{str(e)}</pre>
        """


# =========================
# Run Flask
# =========================

if __name__ == "__main__":
    app.run(debug=True)