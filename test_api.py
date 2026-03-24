"""
╔══════════════════════════════════════════════════════════════════════╗
║   test_api.py — Script de prueba para la API Flask de N-Reinas      ║
╚══════════════════════════════════════════════════════════════════════╝

Ejecutar DESPUÉS de iniciar el servidor:
    python server.py         (en una terminal)
    python test_api.py       (en otra terminal)
"""

import json

# Usamos urllib en lugar de requests para no requerir instalación extra
import urllib.request
import urllib.error

BASE_URL = "http://localhost:5000"


def post_json(endpoint: str, datos: dict) -> dict:
    """Hace una petición POST con datos JSON y retorna la respuesta."""
    url = BASE_URL + endpoint
    cuerpo = json.dumps(datos).encode("utf-8")
    req = urllib.request.Request(
        url, data=cuerpo,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return json.loads(e.read().decode("utf-8"))


def get_json(endpoint: str) -> dict:
    """Hace una petición GET y retorna la respuesta JSON."""
    url = BASE_URL + endpoint
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return json.loads(e.read().decode("utf-8"))


def imprimir_tablero(tablero):
    """Imprime una matriz del tablero de forma visual."""
    n = len(tablero)
    print("  +" + "---+" * n)
    for fila in tablero:
        print("  |" + "".join(" ♛ |" if c else " · |" for c in fila))
        print("  +" + "---+" * n)


# ══════════════════════════════════════════════════════════════════════
# CASOS DE PRUEBA
# ══════════════════════════════════════════════════════════════════════

def prueba_salud():
    print("\n" + "="*55)
    print("  TEST 1: Health-check (GET /salud)")
    print("="*55)
    resp = get_json("/salud")
    print(f"  Estado:   {resp.get('estado')}")
    print(f"  Servicio: {resp.get('servicio')}")
    assert resp.get("estado") == "ok", "❌ Health-check falló"
    print("  ✅ OK")


def prueba_docs():
    print("\n" + "="*55)
    print("  TEST 2: Documentación (GET /docs)")
    print("="*55)
    resp = get_json("/docs")
    endpoints = [e["ruta"] for e in resp.get("endpoints", [])]
    print(f"  Endpoints documentados: {endpoints}")
    print("  ✅ OK")


def prueba_8_reinas_torneo():
    print("\n" + "="*55)
    print("  TEST 3: 8-Reinas con Torneo (POST /resolver)")
    print("="*55)
    
    datos = {
        "n": 8,
        "tam_poblacion": 150,
        "max_generaciones": 1000,
        "tasa_mutacion": 0.1,
        "metodo_seleccion": "torneo",
        "k_torneo": 3
    }
    
    print(f"  Parámetros: {datos}")
    resp = post_json("/resolver", datos)
    
    print(f"\n  Resuelto:    {resp.get('resuelto')}")
    print(f"  Aptitud:     {resp.get('aptitud')}")
    print(f"  Conflictos:  {resp.get('conflictos')}")
    print(f"  Generación:  {resp.get('iteraciones')}")
    print(f"  Tiempo:      {resp.get('tiempo_segundos')}s")
    print(f"  Cromosoma:   {resp.get('solucion')}")
    
    print("\n  Tablero:")
    imprimir_tablero(resp.get("tablero", []))
    
    assert "tablero" in resp, "❌ Falta campo 'tablero'"
    assert "aptitud" in resp, "❌ Falta campo 'aptitud'"
    assert "iteraciones" in resp, "❌ Falta campo 'iteraciones'"
    print("  ✅ Estructura JSON correcta")


def prueba_ruleta():
    print("\n" + "="*55)
    print("  TEST 4: 6-Reinas con Ruleta (POST /resolver)")
    print("="*55)
    
    datos = {
        "n": 6,
        "tam_poblacion": 80,
        "max_generaciones": 500,
        "tasa_mutacion": 0.15,
        "metodo_seleccion": "ruleta"
    }
    
    resp = post_json("/resolver", datos)
    print(f"  Resuelto: {resp.get('resuelto')} | Conflictos: {resp.get('conflictos')}")
    print("  ✅ OK")


def prueba_validacion_errores():
    print("\n" + "="*55)
    print("  TEST 5: Validación de errores (POST /resolver)")
    print("="*55)
    
    # N fuera de rango
    resp = post_json("/resolver", {"n": 50})
    print(f"  N=50 → error: {resp.get('detalle', ['?'])[0]}")
    assert "error" in resp, "❌ Debería retornar error"
    
    # Tasa de mutación inválida
    resp = post_json("/resolver", {"n": 8, "tasa_mutacion": 2.5})
    print(f"  mut=2.5 → error: {resp.get('detalle', ['?'])[0]}")
    assert "error" in resp
    
    # Método inválido
    resp = post_json("/resolver", {"n": 8, "metodo_seleccion": "invalido"})
    print(f"  método=invalido → error: {resp.get('detalle', ['?'])[0]}")
    assert "error" in resp
    
    print("  ✅ Validaciones correctas")


def prueba_n_grande():
    print("\n" + "="*55)
    print("  TEST 6: 12-Reinas (POST /resolver)")
    print("="*55)
    
    datos = {
        "n": 12,
        "tam_poblacion": 200,
        "max_generaciones": 2000,
        "tasa_mutacion": 0.08,
        "metodo_seleccion": "torneo",
        "k_torneo": 5
    }
    
    resp = post_json("/resolver", datos)
    print(f"  Resuelto:   {resp.get('resuelto')}")
    print(f"  Conflictos: {resp.get('conflictos')}")
    print(f"  Tiempo:     {resp.get('tiempo_segundos')}s")
    print("  ✅ OK")


# ══════════════════════════════════════════════════════════════════════
# EJECUTAR TODAS LAS PRUEBAS
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║   N-Reinas AG · Suite de Pruebas de API              ║")
    print("╚══════════════════════════════════════════════════════╝")
    print(f"  Servidor: {BASE_URL}")
    
    try:
        prueba_salud()
        prueba_docs()
        prueba_8_reinas_torneo()
        prueba_ruleta()
        prueba_validacion_errores()
        prueba_n_grande()
        
        print("\n" + "="*55)
        print("  ✅ TODAS LAS PRUEBAS PASARON")
        print("="*55 + "\n")
        
    except ConnectionRefusedError:
        print("\n❌ ERROR: No se puede conectar al servidor.")
        print("   Asegúrate de que 'python server.py' esté corriendo.\n")
    except AssertionError as e:
        print(f"\n❌ PRUEBA FALLIDA: {e}\n")
