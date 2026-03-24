"""
╔══════════════════════════════════════════════════════════════════════╗
║         N-REINAS · ALGORITMO GENÉTICO — API FLASK                   ║
║         server.py  ·  versión 2.1                                   ║
╚══════════════════════════════════════════════════════════════════════╝

Endpoints:
  POST /resolver    → Ejecuta el AG y retorna la solución en JSON
  GET  /salud       → Health-check
  GET  /docs        → Documentación de la API

Método de selección soportados: torneo | ruleta | aptitud
"""

import os, time, traceback
from flask import Flask, request, jsonify
from flask_cors import CORS
from genetic_nqueens import algoritmo_genetico

app = Flask(__name__)
CORS(app, origins="*")


# ══════════════════════════════════════════════════════════════════════
# VALIDACIÓN
# ══════════════════════════════════════════════════════════════════════

def validar(datos: dict):
    """
    Valida y extrae todos los parámetros del cuerpo JSON.

    Reglas:
      n                : int   [1, 30]             requerido
      num_reinas       : int   [1, n]              default = n
      tam_poblacion    : int   [2, 1000]           default = 100
      max_generaciones : int   [1, 10000]          default = 500
      tasa_mutacion    : float [0, 1]              default = 0.1
      metodo_seleccion : str   torneo|ruleta|aptitud  default = torneo
      k_torneo         : int   [2, 10]             default = 3
      elite_ratio      : float [0, 0.5]            default = 0.1
      num_intentos     : int   [1, 100]            default = 1

    Returns:
        (params_dict, None)        si todo es válido.
        (None, lista_de_errores)   si hay errores.
    """
    errores = []

    def _int(key, default, lo, hi):
        v = datos.get(key, default)
        try:
            v = int(v)
            if not (lo <= v <= hi):
                errores.append(f"'{key}' debe estar en [{lo}, {hi}].")
            return v
        except (ValueError, TypeError):
            errores.append(f"'{key}' debe ser un entero.")
            return default

    def _float(key, default, lo, hi):
        v = datos.get(key, default)
        try:
            v = float(v)
            if not (lo <= v <= hi):
                errores.append(f"'{key}' debe estar en [{lo}, {hi}].")
            return v
        except (ValueError, TypeError):
            errores.append(f"'{key}' debe ser decimal.")
            return default

    # Leer n primero para poder validar num_reinas
    raw_n = datos.get("n")
    if raw_n is None:
        errores.append("'n' es requerido.")
        return None, errores
    try:
        n = int(raw_n)
        if n < 1:    errores.append("'n' debe ser al menos 1.")
        elif n > 30: errores.append("'n' debe ser como máximo 30.")
    except (ValueError, TypeError):
        errores.append("'n' debe ser un entero.")
        return None, errores

    num_reinas       = _int("num_reinas",       n,    1,    n)
    tam_poblacion    = _int("tam_poblacion",     100,  2,    1000)
    max_generaciones = _int("max_generaciones",  500,  1,    10000)
    k_torneo         = _int("k_torneo",          3,    2,    10)
    num_intentos     = _int("num_intentos",      1,    1,    100)   # ← nuevo
    tasa_mutacion    = _float("tasa_mutacion",   0.1,  0.0,  1.0)
    elite_ratio      = _float("elite_ratio",     0.1,  0.0,  0.5)

    metodo = datos.get("metodo_seleccion", "torneo")
    if metodo not in ("torneo", "ruleta", "aptitud"):
        errores.append("'metodo_seleccion' debe ser 'torneo', 'ruleta' o 'aptitud'.")

    if num_reinas > n:
        errores.append(f"'num_reinas' ({num_reinas}) no puede superar 'n' ({n}).")

    if errores:
        return None, errores

    return {
        "n":                n,
        "num_reinas":       num_reinas,
        "tam_poblacion":    tam_poblacion,
        "max_generaciones": max_generaciones,
        "tasa_mutacion":    tasa_mutacion,
        "metodo_seleccion": metodo,
        "k_torneo":         k_torneo,
        "elite_ratio":      elite_ratio,
        "num_intentos":     num_intentos,   # ← nuevo
    }, None


# ══════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════════

@app.route("/salud", methods=["GET"])
def salud():
    """Health-check del servidor."""
    return jsonify({
        "estado":   "ok",
        "servicio": "N-Reinas AG v2.1",
        "metodos_seleccion": ["torneo", "ruleta", "aptitud"],
        "timestamp": int(time.time()),
    }), 200


@app.route("/resolver", methods=["POST"])
def resolver():
    """
    Ejecuta el Algoritmo Genético y retorna la solución.

    BODY JSON (Content-Type: application/json):
    ────────────────────────────────────────────
    {
      "n"                : 8,           ← requerido: tamaño tablero
      "num_reinas"       : 8,           ← opcional: reinas a colocar (≤n)
      "tam_poblacion"    : 100,         ← opcional
      "max_generaciones" : 500,         ← opcional
      "tasa_mutacion"    : 0.1,         ← opcional
      "metodo_seleccion" : "torneo",    ← "torneo" | "ruleta" | "aptitud"
      "k_torneo"         : 3,           ← opcional (solo torneo)
      "elite_ratio"      : 0.1,         ← opcional
      "num_intentos"     : 1            ← opcional: corridas del AG
    }

    RESPUESTA (200):
    ────────────────
    {
      "tablero"          : [[0,1,0,...], ...],
      "aptitud"          : 28,
      "iteraciones"      : 47,
      "conflictos"       : 0,
      "resuelto"         : true,
      "solucion"         : [3,6,2,7,1,4,0,5],
      "intento_ganador"  : 1,
      "tiempo_segundos"  : 0.083,
      "historial_aptitud": [18, 22, ...],
      "parametros_usados": { ... }
    }
    """
    if not request.is_json:
        return jsonify({"error": "Se requiere Content-Type: application/json"}), 400

    datos = request.get_json(silent=True)
    if not datos:
        return jsonify({"error": "Cuerpo JSON vacío o inválido."}), 400

    params, errores = validar(datos)
    if errores:
        return jsonify({"error": "Parámetros inválidos.", "detalle": errores}), 400

    try:
        t0 = time.time()
        res = algoritmo_genetico(**params)
        tiempo = round(time.time() - t0, 4)

        return jsonify({
            "tablero":           res["tablero"],
            "aptitud":           res["aptitud"],
            "iteraciones":       res["generacion"],
            "conflictos":        res["conflictos"],
            "resuelto":          res["resuelto"],
            "solucion":          res["solucion"],
            "intento_ganador":   res["intento"] + 1,   # base 1 para el cliente
            "tiempo_segundos":   tiempo,
            "historial_aptitud": res["historial"],
            "parametros_usados": params,
        }), 200

    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": "Error interno.", "detalle": str(exc)}), 500


@app.route("/docs", methods=["GET"])
def docs():
    """Documentación de la API."""
    return jsonify({
        "servicio": "N-Reinas · Algoritmo Genético API v2.1",
        "metodos_seleccion_disponibles": {
            "torneo":  "k participantes aleatorios; gana el de mayor aptitud.",
            "ruleta":  "Probabilidad proporcional a la aptitud (roulette wheel).",
            "aptitud": "Rank-based: probabilidad ∝ rango ordinal. Evita superindividuo.",
        },
        "parametros": {
            "n":                "int  [1-30]    requerido — tamaño del tablero",
            "num_reinas":       "int  [1-n]     opcional  — reinas a colocar (default=n)",
            "tam_poblacion":    "int  [2-1000]  opcional  — default 100",
            "max_generaciones": "int  [1-10000] opcional  — default 500",
            "tasa_mutacion":    "float[0-1]     opcional  — default 0.1",
            "metodo_seleccion": "str            opcional  — torneo|ruleta|aptitud",
            "k_torneo":         "int  [2-10]    opcional  — default 3",
            "elite_ratio":      "float[0-0.5]   opcional  — default 0.1",
            "num_intentos":     "int  [1-100]   opcional  — corridas del AG (default 1)",
        },
        "ejemplo_curl": (
            "curl -X POST http://localhost:5000/resolver "
            "-H 'Content-Type: application/json' "
            "-d '{\"n\":8,\"metodo_seleccion\":\"aptitud\",\"num_intentos\":3}'"
        ),
    }), 200


@app.errorhandler(404)
def not_found(e):
    return jsonify({
        "error": "Endpoint no encontrado.",
        "disponibles": ["/resolver (POST)", "/salud (GET)", "/docs (GET)"]
    }), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Método HTTP no permitido."}), 405


# ══════════════════════════════════════════════════════════════════════
# INICIO
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    port  = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV") == "development"
    print("╔════════════════════════════════════════╗")
    print("║  N-Reinas AG  ·  Flask API  v2.1       ║")
    print("╠════════════════════════════════════════╣")
    print(f"║  http://localhost:{port}/resolver        ║")
    print(f"║  http://localhost:{port}/salud           ║")
    print(f"║  http://localhost:{port}/docs            ║")
    print("╚════════════════════════════════════════╝")
    app.run(host="0.0.0.0", port=port, debug=debug)