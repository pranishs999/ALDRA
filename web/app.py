"""Flask application for the ALDRA domain predictor."""
from flask import Flask, jsonify, render_template, request

from web.inference import available_models, health, predict

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024  # 32 KB request limit


@app.get("/")
def index():
    return render_template("index.html", models=available_models())


@app.get("/health")
def health_endpoint():
    status = health()
    code = 200 if status["status"] == "ready" else 503
    return jsonify(status), code


@app.post("/predict")
def predict_endpoint():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(success=False, error="Send a JSON object."), 400

    query = payload.get("query")
    model_name = payload.get("model", "mlp")
    if not isinstance(query, str):
        return jsonify(success=False, error="'query' must be a string."), 400
    if model_name not in {"mlp", "logistic_regression"}:
        return jsonify(success=False, error="Unknown model selection."), 400

    try:
        result = predict(query, model_name)
        return jsonify(result)
    except ValueError as error:
        return jsonify(success=False, error=str(error)), 400
    except FileNotFoundError as error:
        return jsonify(
            success=False,
            error=str(error),
            hint="Train ALDRA and save its vectorizer/model artifacts first.",
        ), 503
    except Exception:
        app.logger.exception("ALDRA prediction failed")
        return jsonify(
            success=False,
            error="Prediction failed because of an internal model error.",
        ), 500


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify(success=False, error="Request is too large."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
