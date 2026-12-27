from flask import Flask, jsonify
from flask_cors import CORS

from predict import predict_bp
from market_movers import movers_bp
from scanner import scanner_bp

app = Flask(__name__)
CORS(app)  # Sob endpoint-ei CORS auto-enable thakbe

# Sob blueprint register kora
app.register_blueprint(predict_bp)
app.register_blueprint(movers_bp)
app.register_blueprint(scanner_bp)


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status": "running",
        "endpoints": [
            "/predict?symbol=TCS",
            "/market-movers?index=NIFTY%20500",
            "/scan-top?limit=15&max_price=500&min_score=70&min_prob=60",
        ]
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)