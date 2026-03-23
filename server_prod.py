"""
server.py — API Flask para N-Reinas (versión producción / Render)

Cambios respecto a la versión local:
  - CORS abierto para permitir peticiones desde Netlify
  - Puerto leído de la variable de entorno PORT (Render lo inyecta)
  - debug=False en producción
"""

import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import time
import traceback

from genetic_nqueens import algoritmo_genetico

app = Flask(__name__)

# Permitir peticiones desde cualquier origen (ajusta si quieres restringir
# solo a tu dominio de Netlify, p.ej. origins=["https://tu-app.netlify.app"])
CORS(app, origins="*")


# ══════════════════════════════════════════════════════════════════════
# VALIDACIÓN
# ══════════════════════════════════════════════════════════════════════

def validar_parametros(datos):
    errores = []

    n = datos.get("n")
    if n is None:
        errores.append("'n' es requerido.")
    else:
        try:
            n = int(n)
            if n < 1:   errores.append("'n' debe ser al menos 1.")
            elif n > 30: errores.append("'n' debe ser como máximo 30.")
        except (ValueError, TypeError):
            errores.append("'n' debe ser un entero.")

    def _int(key, default, lo, hi):
        v = datos.get(key, default)
        try:
            v = int(v)
            if not (lo <= v <= hi):
                errores.append(f"'{key}' debe estar en [{lo}, {hi}].")
        except (ValueError, TypeError):
            errores.append(f"'{key}' debe ser entero.")
            v = default
        return v

    def _float(key, default, lo, hi):
        v = datos.get(key, default)
        try:
            v = float(v)
            if not (lo <= v <= hi):
                errores.append(f"'{key}' debe estar en [{lo}, {hi}].")
        except (ValueError, TypeError):
            errores.append(f"'{key}' debe ser decimal.")
            v = default
        return v

    tam_poblacion    = _int("tam_poblacion",    100,  2,     1000)
    max_generaciones = _int("max_generaciones", 500,  1,    10000)
    k_torneo         = _int("k_torneo",           3,  2,       10)
    tasa_mutacion    = _float("tasa_mutacion",  0.1,  0.0,    1.0)
    elite_ratio      = _float("elite_ratio",    0.1,  0.0,    0.5)

    metodo = datos.get("metodo_seleccion", "torneo")
    if metodo not in ("torneo", "ruleta"):
        errores.append("'metodo_seleccion' debe ser 'torneo' o 'ruleta'.")

    if errores:
        return None, errores

    return {
        "n":                n,
        "tam_poblacion":    tam_poblacion,
        "max_generaciones": max_generaciones,
        "tasa_mutacion":    tasa_mutacion,
        "metodo_seleccion": metodo,
        "k_torneo":         k_torneo,
        "elite_ratio":      elite_ratio,
    }, None


# ══════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════════

@app.route("/salud", methods=["GET"])
def salud():
    return jsonify({"estado": "ok", "servicio": "N-Reinas AG", "timestamp": int(time.time())}), 200


@app.route("/resolver", methods=["POST"])
def resolver():
    if not request.is_json:
        return jsonify({"error": "Se requiere Content-Type: application/json"}), 400

    datos = request.get_json(silent=True)
    if datos is None:
        return jsonify({"error": "Cuerpo JSON inválido o vacío."}), 400

    params, errores = validar_parametros(datos)
    if errores:
        return jsonify({"error": "Parámetros inválidos.", "detalle": errores}), 400

    try:
        inicio = time.time()
        resultado = algoritmo_genetico(
            n=params["n"],
            tam_poblacion=params["tam_poblacion"],
            max_generaciones=params["max_generaciones"],
            tasa_mutacion=params["tasa_mutacion"],
            metodo_seleccion=params["metodo_seleccion"],
            k_torneo=params["k_torneo"],
            elite_ratio=params["elite_ratio"]
        )
        tiempo = round(time.time() - inicio, 4)

        return jsonify({
            "tablero":           resultado["tablero"],
            "aptitud":           resultado["aptitud"],
            "iteraciones":       resultado["generacion"],
            "conflictos":        resultado["conflictos"],
            "resuelto":          resultado["resuelto"],
            "solucion":          resultado["solucion"],
            "tiempo_segundos":   tiempo,
            "historial_aptitud": resultado["historial"],
            "parametros_usados": params,
        }), 200

    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": "Error interno.", "detalle": str(exc)}), 500


@app.route("/docs", methods=["GET"])
def docs():
    return jsonify({
        "servicio": "N-Reinas · Algoritmo Genético API",
        "endpoints": [
            {"ruta": "GET /salud",   "desc": "Health-check"},
            {"ruta": "POST /resolver","desc": "Ejecutar AG"},
            {"ruta": "GET /docs",    "desc": "Esta documentación"},
        ]
    }), 200


@app.errorhandler(404)
def no_encontrado(e):
    return jsonify({"error": "Endpoint no encontrado.", "disponibles": ["/resolver", "/salud", "/docs"]}), 404


# ══════════════════════════════════════════════════════════════════════
# INICIO
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV") == "development"
    print(f"🚀 Servidor corriendo en puerto {port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
