from flask import Blueprint, request, jsonify
from ml_engine.features import normalize_symbol
from ml_engine.ensemble import run_ensemble

predict_bp = Blueprint("predict", __name__)


@predict_bp.route("/predict", methods=["GET"])
def predict():
    symbol = request.args.get("symbol", "TCS")
    ticker = normalize_symbol(symbol)
    use_chronos = request.args.get("use_chronos", "true").lower() in ("1", "true", "yes")

    try:
        result = run_ensemble(
            symbol=ticker,
            use_chronos=use_chronos,
        )
        result["symbol"] = ticker

        return jsonify({
            "status": "success",
            "data": result,
        })
    except ValueError as ve:
        return jsonify({"status": "error", "message": str(ve)}), 404
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500