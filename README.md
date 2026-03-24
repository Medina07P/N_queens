# ♛ N-Reinas · Algoritmo Genético

Proyecto completo para resolver el **Problema de las N-Reinas** usando
un **Algoritmo Genético**, con interfaz gráfica Tkinter y API REST Flask.

---

## 📁 Estructura del Proyecto

```
nqueens-ag/
├── genetic_nqueens.py   ← Núcleo del algoritmo genético
├── interface.py         ← Interfaz gráfica Tkinter
├── server.py            ← API REST con Flask
├── test_api.py          ← Suite de pruebas de la API
└── README.md            ← Este archivo
```

---

## 🚀 Instalación

### Requisitos
- Python 3.8+
- pip

### Instalar dependencias

```bash
pip install flask flask-cors matplotlib
```

> **Nota:** `tkinter` viene incluido con Python en Windows y macOS.
> En Linux: `sudo apt install python3-tk`

---

## ▶️ Uso

### Opción 1 — Interfaz Gráfica (Tkinter)

```bash
python interface.py
```

Abre una ventana con:
- Panel de parámetros configurables
- Botón de ejecución con progreso en tiempo real
- Visualización del tablero con las reinas
- Gráfica de evolución de la aptitud

### Opción 2 — API Flask

```bash
python server.py
```

El servidor arranca en `http://localhost:5000`.

#### Probar la API:

```bash
# Health-check
curl http://localhost:5000/salud

# Resolver 8-Reinas con torneo
curl -X POST http://localhost:5000/resolver \
     -H "Content-Type: application/json" \
     -d '{
           "n": 8,
           "tam_poblacion": 100,
           "max_generaciones": 500,
           "tasa_mutacion": 0.1,
           "metodo_seleccion": "torneo"
         }'

# Documentación
curl http://localhost:5000/docs
```

#### Suite de pruebas automáticas:

```bash
# (Con el servidor corriendo en otra terminal)
python test_api.py
```

### Opción 3 — Módulo directo

```python
from genetic_nqueens import algoritmo_genetico, imprimir_tablero

resultado = algoritmo_genetico(
    n=8,
    tam_poblacion=100,
    max_generaciones=1000,
    tasa_mutacion=0.1,
    metodo_seleccion="torneo"
)

print(f"Resuelto: {resultado['resuelto']}")
print(f"Conflictos: {resultado['conflictos']}")
print(imprimir_tablero(resultado['solucion']))
```

---

## 🧬 Algoritmo Genético — Explicación

### Representación (Cromosoma)

Un individuo es una **permutación** de `[0..N-1]`:
```
[3, 6, 2, 7, 1, 4, 0, 5]
 ^                      ^
col 0: reina en fila 3  col 7: reina en fila 5
```
Esta representación garantiza que no haya conflictos de fila ni columna.
Solo se busca eliminar conflictos diagonales.

### Función de Aptitud

```
aptitud = C(N,2) - conflictos_diagonales
```
- Aptitud máxima = `N*(N-1)/2` → solución perfecta (0 conflictos)
- Aptitud mínima = 0 → todas las reinas en conflicto

### Selección por Torneo

Se eligen `k` individuos al azar y el de mayor aptitud pasa a ser padre.
Mayor `k` → mayor presión selectiva → convergencia más rápida pero menos diversidad.

### Selección por Ruleta

Probabilidad proporcional a la aptitud relativa de cada individuo.
Más diversidad, más aleatoriedad, útil para problemas con muchos óptimos locales.

### Cruce OX (Order Crossover)

1. Seleccionar segmento aleatorio del padre1
2. Copiar ese segmento al hijo1
3. Rellenar el resto con los elementos del padre2 (en orden, omitiendo duplicados)

Garantiza que el hijo sea siempre una permutación válida.

### Mutación por Swap

Con probabilidad `tasa_mutacion`, intercambia dos posiciones aleatorias.
Mantiene la propiedad de permutación y explora vecindades de la solución actual.

### Elitismo

El top `elite_ratio` de la generación actual se preserva automáticamente
en la siguiente generación. Garantiza que la calidad nunca disminuya.

---

## 🔌 API — Referencia

### `POST /resolver`

**Body JSON:**

| Campo | Tipo | Default | Rango | Descripción |
|---|---|---|---|---|
| `n` | int | — | 1–30 | Tamaño del tablero |
| `tam_poblacion` | int | 100 | 2–1000 | Individuos por generación |
| `max_generaciones` | int | 500 | 1–10000 | Iteraciones máximas |
| `tasa_mutacion` | float | 0.1 | 0–1 | Probabilidad de mutación |
| `metodo_seleccion` | str | "torneo" | torneo/ruleta | Método de selección |
| `k_torneo` | int | 3 | 2–10 | Participantes por torneo |
| `elite_ratio` | float | 0.1 | 0–0.5 | Fracción de élite |

**Respuesta exitosa (200):**

```json
{
  "tablero": [[0,1,0,...], ...],
  "aptitud": 28,
  "iteraciones": 142,
  "conflictos": 0,
  "resuelto": true,
  "solucion": [3,6,2,7,1,4,0,5],
  "tiempo_segundos": 0.43,
  "historial_aptitud": [10, 18, 24, ...]
}
```

### `GET /salud`
Health-check. Retorna `{"estado": "ok"}`.

### `GET /docs`
Documentación completa de la API en JSON.

---

## 🎯 Notas de Rendimiento

| N | Complejidad | Tiempo estimado |
|---|---|---|
| 4–8 | Baja | < 1s |
| 10–15 | Media | 1–5s |
| 20–25 | Alta | 5–30s |
| 30 | Muy alta | 30–120s |

Para N > 20, aumentar `tam_poblacion` a 300+ y `max_generaciones` a 3000+.

### Ejemplo de representación — N=4

Cromosoma: `[1, 3, 0, 2]`
```
  +---+---+---+---+
4 | · | · | Q | · |
  +---+---+---+---+
3 | · | · | · | Q |
  +---+---+---+---+
2 | Q | · | · | · |
  +---+---+---+---+
1 | · | Q | · | · |
  +---+---+---+---+
     A   B   C   D
```
índice = columna, valor = fila donde va la reina