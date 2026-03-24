"""
╔══════════════════════════════════════════════════════════════════════╗
║         PROBLEMA DE LAS N-REINAS — ALGORITMO GENÉTICO               ║
║         genetic_nqueens.py  ·  versión 2.0                          ║
╚══════════════════════════════════════════════════════════════════════╝

DESCRIPCIÓN GENERAL:
--------------------
Resuelve el problema de las N-Reinas mediante un Algoritmo Genético (AG).
Soporta tablero N×N con num_reinas reinas (num_reinas ≤ N).

REPRESENTACIÓN:
---------------
Individuo = lista de num_reinas enteros, cada uno en [0, N-1].
El índice representa la COLUMNA y el valor representa la FILA.
Cuando num_reinas == N se usa permutación estricta → garantiza sin
conflictos de fila/columna de partida, solo quedan diagonales.

TRES MÉTODOS DE SELECCIÓN:
---------------------------
  1. torneo  → k participantes aleatorios; gana el de mayor aptitud.
  2. ruleta  → Proporcional a aptitud (roulette wheel selection).
  3. aptitud → Por RANGO (rank-based): usa la posición ordinal, no el
               valor absoluto de aptitud. Evita el superindividuo.

FLUJO:
------
  Gen 0 : Población inicial aleatoria (permutaciones o aleatorio)
  Gen 1+: Evaluación → Selección → Cruce OX → Mutación → Reemplazo
"""

import random
from typing import List, Tuple, Callable, Optional


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 1 — INICIALIZACIÓN
# ══════════════════════════════════════════════════════════════════════

def crear_individuo(n: int, num_reinas: int) -> List[int]:
    """
    Crea un individuo aleatorio.

    Si num_reinas == n → permutación de [0..n-1] (garantiza no-repetición
    de fila/columna; solo quedan conflictos diagonales por resolver).
    Si num_reinas < n → valores aleatorios en [0, n-1] (la función de
    aptitud penaliza tanto filas como diagonales repetidas).

    Args:
        n         : Tamaño del tablero N×N.
        num_reinas: Número de reinas a colocar (≤ n).
    Returns:
        Lista de num_reinas enteros representando filas.
    """
    if num_reinas == n:
        ind = list(range(n))
        random.shuffle(ind)
        return ind
    return [random.randint(0, n - 1) for _ in range(num_reinas)]


def inicializar_poblacion(tam_poblacion: int, n: int, num_reinas: int) -> List[List[int]]:
    """
    Genera la población inicial maximizando diversidad genética.

    Evita cromosomas duplicados hasta donde sea posible (importante para
    una exploración amplia del espacio de búsqueda en la generación 0).

    Args:
        tam_poblacion: Tamaño de la población.
        n            : Tamaño del tablero.
        num_reinas   : Número de reinas.
    Returns:
        Lista de tam_poblacion individuos.
    """
    poblacion, vistos = [], set()
    for _ in range(tam_poblacion * 20):
        if len(poblacion) >= tam_poblacion:
            break
        ind = crear_individuo(n, num_reinas)
        clave = tuple(ind)
        if clave not in vistos:
            vistos.add(clave)
            poblacion.append(ind)
    # Completar si el espacio combinatorio es muy pequeño
    while len(poblacion) < tam_poblacion:
        poblacion.append(crear_individuo(n, num_reinas))
    return poblacion


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 2 — FUNCIÓN DE APTITUD (FITNESS)
# ══════════════════════════════════════════════════════════════════════

def contar_conflictos(individuo: List[int], n: int) -> int:
    """
    Cuenta pares de reinas en conflicto (fila o diagonal).

    Dos reinas en columnas i y j están en conflicto si:
      · Misma fila:     individuo[i] == individuo[j]
      · Misma diagonal: |i - j| == |individuo[i] - individuo[j]|

    Con la representación por permutación (num_reinas == n), los conflictos
    de fila son imposibles por construcción; solo aparecen diagonales.

    Args:
        individuo: Cromosoma (lista de filas por columna).
        n        : Tamaño del tablero (reservado para validaciones futuras).
    Returns:
        Número de pares en conflicto. 0 = solución perfecta.
    """
    nr = len(individuo)
    conflictos = 0
    for i in range(nr):
        for j in range(i + 1, nr):
            if individuo[i] == individuo[j]:
                conflictos += 1
            elif abs(i - j) == abs(individuo[i] - individuo[j]):
                conflictos += 1
    return conflictos


def aptitud_ind(individuo: List[int], n: int) -> int:
    """
    Aptitud = máx_posibles_conflictos − conflictos_reales.

    Máximo = C(num_reinas, 2) = nr*(nr-1)/2.
    Aptitud máxima = 0 conflictos = solución perfecta.
    Esto convierte la minimización de conflictos en un problema de
    maximización estándar para los algoritmos evolutivos.

    Args:
        individuo: Cromosoma a evaluar.
        n        : Tamaño del tablero.
    Returns:
        Entero en [0, nr*(nr-1)/2].
    """
    nr = len(individuo)
    return (nr * (nr - 1) // 2) - contar_conflictos(individuo, n)


def es_solucion(individuo: List[int], n: int) -> bool:
    """Retorna True si el individuo no tiene ningún conflicto."""
    return contar_conflictos(individuo, n) == 0


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 3 — MÉTODOS DE SELECCIÓN
# ══════════════════════════════════════════════════════════════════════

def seleccion_torneo(
    poblacion: List[List[int]],
    aptitudes: List[int],
    k: int = 3
) -> List[int]:
    """
    SELECCIÓN POR TORNEO.

    Elige k individuos al azar de la población y retorna el de mayor aptitud.
    Repitiendo el proceso se seleccionan los padres para el cruce.

    Parámetro k controla la presión selectiva:
      · k=2   → presión baja, alta diversidad.
      · k=3-5 → balance recomendado para N-Reinas.
      · k≥7   → convergencia rápida, riesgo de pérdida de diversidad.

    Ventajas: robusto, eficiente O(k), no necesita normalización de aptitudes.

    Args:
        poblacion : Lista de cromosomas.
        aptitudes : Aptitud de cada individuo (mismo índice).
        k         : Número de participantes del torneo.
    Returns:
        Copia del cromosoma ganador.
    """
    candidatos = random.sample(range(len(poblacion)), min(k, len(poblacion)))
    ganador = max(candidatos, key=lambda i: aptitudes[i])
    return poblacion[ganador][:]


def seleccion_ruleta(
    poblacion: List[List[int]],
    aptitudes: List[int]
) -> List[int]:
    """
    SELECCIÓN POR RULETA (Fitness Proportionate Selection).

    Cada individuo ocupa un sector de la ruleta proporcional a su aptitud.
    Un número aleatorio determina qué sector —y por tanto qué individuo— es
    seleccionado.

    Fórmula: P(individuo_i) = aptitud_i / Σ aptitudes

    Ventaja: respeta la magnitud exacta de las aptitudes.
    Desventaja: si un individuo tiene aptitud muy alta, domina la ruleta
    y reduce la diversidad (problema del superindividuo). Para mitigarlo
    se suma ε = 1e-6 evitando probabilidad exactamente 0.

    Args:
        poblacion : Lista de cromosomas.
        aptitudes : Aptitud de cada individuo.
    Returns:
        Copia del cromosoma seleccionado.
    """
    eps = 1e-6
    ajustadas = [a + eps for a in aptitudes]
    total = sum(ajustadas)
    punto = random.uniform(0, total)
    acum = 0.0
    for ind, apt in zip(poblacion, ajustadas):
        acum += apt
        if acum >= punto:
            return ind[:]
    return poblacion[-1][:]


def seleccion_aptitud(
    poblacion: List[List[int]],
    aptitudes: List[int]
) -> List[int]:
    """
    SELECCIÓN POR RANGO / APTITUD (Rank-Based Selection).

    Resuelve el problema del superindividuo de la ruleta clásica asignando
    probabilidades basadas en la POSICIÓN ordinal (rango) y no en el valor
    absoluto de la aptitud.

    PROCEDIMIENTO:
      1. Ordenar individuos de peor (rango 1) a mejor (rango N).
      2. Probabilidad de selección ∝ rango: P(i) = rango_i / Σ rangos.
      3. Aplicar ruleta sobre estas probabilidades normalizadas por rango.

    Ejemplo (N=4): aptitudes [10, 100, 30, 5]
      Orden: índices [3, 0, 2, 1] → rangos [2, 4, 3, 1]
      Probabilidades: [2/10, 4/10, 3/10, 1/10] = [20%, 40%, 30%, 10%]
      El superindividuo (apt=100) solo tiene 40% en vez de ~78% con ruleta.

    Ventaja sobre ruleta: distribución más equitativa, más diversidad.
    Ventaja sobre torneo: considera toda la población, no solo k candidatos.

    Args:
        poblacion : Lista de cromosomas.
        aptitudes : Aptitud de cada individuo.
    Returns:
        Copia del cromosoma seleccionado.
    """
    n = len(poblacion)
    # Ordenar por aptitud ascendente y asignar rango 1..n
    orden = sorted(range(n), key=lambda i: aptitudes[i])
    rangos = [0] * n
    for rango, idx in enumerate(orden, start=1):
        rangos[idx] = rango

    total = sum(rangos)
    punto = random.uniform(0, total)
    acum = 0.0
    for idx, r in enumerate(rangos):
        acum += r
        if acum >= punto:
            return poblacion[idx][:]
    return poblacion[orden[-1]][:]


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 4 — CRUCE MULTIPUNTO (ORDER CROSSOVER — OX)
# ══════════════════════════════════════════════════════════════════════

def cruce_ox(padre1: List[int], padre2: List[int], n: int) -> Tuple[List[int], List[int]]:
    """
    CRUCE DE ORDEN OX (Order Crossover) — operador multipunto.

    Diseñado para cromosomas de tipo permutación. GARANTIZA que el hijo
    generado es siempre una permutación válida (sin duplicados ni faltantes),
    lo cual es esencial para la representación elegida.

    PROCEDIMIENTO (para num_reinas == n):
      1. Elegir aleatoriamente dos puntos de corte p1 y p2.
      2. Copiar segmento [p1..p2] del padre1 al hijo1 (conserva posición).
      3. Rellenar posiciones restantes de hijo1 con elementos de padre2
         en orden circular desde p2+1, omitiendo los ya copiados.
      4. Generar hijo2 simétricamente (intercambiar roles de padres).

    El OX preserva los "bloques constructivos" (building blocks):
    subsecuencias de alta calidad ya descubiertas por generaciones anteriores.
    Esto acelera la convergencia vs. cruce de un solo punto.

    Para num_reinas < n: cruce de 1 punto simple (valores no son permutación).

    Args:
        padre1, padre2: Cromosomas padres.
        n             : Tamaño del tablero.
    Returns:
        Tupla (hijo1, hijo2) ambos cromosomas válidos.
    """
    nr = len(padre1)

    # Cruce de 1 punto para cromosomas no-permutación
    if nr < n:
        pt = random.randint(1, nr - 1)
        return padre1[:pt] + padre2[pt:], padre2[:pt] + padre1[pt:]

    # Cruce OX para permutaciones
    p1, p2 = sorted(random.sample(range(nr), 2))

    def _ox(pa: List[int], pb: List[int]) -> List[int]:
        hijo = [None] * nr
        hijo[p1:p2 + 1] = pa[p1:p2 + 1]
        usados = set(pa[p1:p2 + 1])
        restantes = [x for x in (pb[p2 + 1:] + pb[:p2 + 1]) if x not in usados]
        posiciones = [(p2 + 1 + i) % nr for i in range(nr - (p2 - p1 + 1))]
        for pos, val in zip(posiciones, restantes):
            hijo[pos] = val
        return hijo

    return _ox(padre1, padre2), _ox(padre2, padre1)


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 5 — MUTACIÓN
# ══════════════════════════════════════════════════════════════════════

def mutar(individuo: List[int], tasa: float, n: int) -> List[int]:
    """
    MUTACIÓN POR INTERCAMBIO (Swap Mutation).

    Selecciona dos posiciones aleatorias e intercambia sus valores.
    Mantiene la propiedad de permutación (no introduce duplicados).

    ROL DE LA MUTACIÓN:
    El cruce explota conocimiento acumulado (explotación / exploitation).
    La mutación introduce perturbaciones que permiten saltar barreras de
    aptitud y explorar regiones no alcanzables solo por cruce.
    Sin mutación, el AG converge prematuramente.

    Número de swaps: max(1, int(n * tasa)) → proporcional a la tasa y N.
    Para num_reinas < n: mutación por reset (nuevo valor aleatorio en [0,n-1]).

    Tasas recomendadas:
      · 0.01 – 0.05 : poca exploración (riesgo convergencia prematura)
      · 0.05 – 0.15 : balance recomendado para N-Reinas
      · 0.15 – 0.30 : alta exploración (puede degradar soluciones)
      · > 0.30       : búsqueda casi aleatoria

    Args:
        individuo: Cromosoma a mutar.
        tasa     : Probabilidad de mutación [0, 1].
        n        : Tamaño del tablero.
    Returns:
        Cromosoma mutado (copia del original).
    """
    res = individuo[:]
    nr = len(res)
    if nr < 2:
        return res

    if nr == n:
        # Swap mutation para permutaciones
        for _ in range(max(1, int(nr * tasa))):
            if random.random() < tasa:
                i, j = random.sample(range(nr), 2)
                res[i], res[j] = res[j], res[i]
    else:
        # Reset mutation para no-permutaciones
        for i in range(nr):
            if random.random() < tasa:
                res[i] = random.randint(0, n - 1)
    return res


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 6 — REEMPLAZO CON ELITISMO
# ══════════════════════════════════════════════════════════════════════

def reemplazar_poblacion(
    poblacion_actual: List[List[int]],
    nueva_poblacion: List[List[int]],
    aptitudes_actual: List[int],
    elite_ratio: float = 0.1
) -> List[List[int]]:
    """
    REEMPLAZO GENERACIONAL CON ELITISMO.

    Preserva los mejores elite_ratio% individuos de la generación actual,
    garantizando la propiedad de monotonía: la mejor solución jamás empeora.

    PROCEDIMIENTO:
      1. Ordenar población actual por aptitud descendente.
      2. Copiar top num_elite individuos directamente a la sig. generación.
      3. Completar con hijos de nueva_poblacion hasta alcanzar tam_poblacion.

    elite_ratio = 0.10 (10%) es el valor por defecto recomendado.
    Valores mayores aumentan la estabilidad pero reducen la diversidad.

    Args:
        poblacion_actual : Generación anterior.
        nueva_poblacion  : Hijos generados por cruce + mutación.
        aptitudes_actual : Aptitudes de poblacion_actual.
        elite_ratio      : Fracción de élite [0, 0.5].
    Returns:
        Nueva población del mismo tamaño que poblacion_actual.
    """
    tam = len(poblacion_actual)
    num_elite = max(1, int(tam * elite_ratio))
    orden = sorted(range(tam), key=lambda i: aptitudes_actual[i], reverse=True)
    elite = [poblacion_actual[i][:] for i in orden[:num_elite]]
    return (elite + nueva_poblacion)[:tam]


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 7 — ALGORITMO GENÉTICO PRINCIPAL
# ══════════════════════════════════════════════════════════════════════

def algoritmo_genetico(
    n: int,
    num_reinas: int,
    tam_poblacion: int,
    max_generaciones: int,
    tasa_mutacion: float,
    metodo_seleccion: str = "torneo",
    k_torneo: int = 3,
    elite_ratio: float = 0.1,
    callback_progreso: Optional[Callable] = None
) -> dict:
    """
    ALGORITMO GENÉTICO COMPLETO para el problema de N-Reinas.

    FLUJO:
      Gen 0 : Inicializar tam_poblacion permutaciones aleatorias.
      Gen 1+:
        1. Evaluar aptitud de cada individuo.
        2. Si mejor_aptitud == máximo → SOLUCIÓN ENCONTRADA → terminar.
        3. Seleccionar pares de padres (torneo | ruleta | aptitud).
        4. Cruzar con OX multipunto → dos hijos por par.
        5. Mutar hijos con probabilidad tasa_mutacion.
        6. Reemplazar: élite + nuevos hijos.
      Retornar mejor individuo encontrado en toda la ejecución.

    Args:
        n                : Tamaño del tablero (N×N).
        num_reinas       : Número de reinas a ubicar (≤ n).
        tam_poblacion    : Número de individuos por generación.
        max_generaciones : Límite máximo de iteraciones.
        tasa_mutacion    : Probabilidad de mutación [0, 1].
        metodo_seleccion : "torneo" | "ruleta" | "aptitud".
        k_torneo         : Participantes por torneo (solo si torneo).
        elite_ratio      : Fracción de élite preservada [0, 0.5].
        callback_progreso: Función(gen, mejor_apt, conflictos) opcional.

    Returns:
        dict con claves: solucion, aptitud, conflictos, generacion,
                         historial, resuelto, tablero.
    """
    # Validaciones de entrada
    if n < 1:
        raise ValueError("N debe ser al menos 1.")
    if not (1 <= num_reinas <= n):
        raise ValueError(f"num_reinas debe estar en [1, {n}].")
    if tam_poblacion < 2:
        raise ValueError("La población debe tener al menos 2 individuos.")
    if not (0.0 <= tasa_mutacion <= 1.0):
        raise ValueError("tasa_mutacion debe estar en [0, 1].")
    if metodo_seleccion not in ("torneo", "ruleta", "aptitud"):
        raise ValueError("metodo_seleccion debe ser 'torneo', 'ruleta' o 'aptitud'.")

    # Inicialización
    poblacion = inicializar_poblacion(tam_poblacion, n, num_reinas)
    historial, mejor_global, mejor_apt_global, gen_mejor = [], None, -1, 0
    apt_maxima = num_reinas * (num_reinas - 1) // 2

    for gen in range(max_generaciones):
        # Evaluación
        aptitudes = [aptitud_ind(ind, n) for ind in poblacion]

        # Mejor de la generación
        idx_m = max(range(len(poblacion)), key=lambda i: aptitudes[i])
        mejor_gen, mejor_apt_gen = poblacion[idx_m], aptitudes[idx_m]

        if mejor_apt_gen > mejor_apt_global:
            mejor_global, mejor_apt_global, gen_mejor = mejor_gen[:], mejor_apt_gen, gen

        historial.append(mejor_apt_gen)
        if callback_progreso:
            callback_progreso(gen, mejor_apt_gen, apt_maxima - mejor_apt_gen)

        # Criterio de parada
        if es_solucion(mejor_gen, n):
            mejor_global, gen_mejor = mejor_gen[:], gen
            break

        # Generación de nueva población
        nueva = []
        while len(nueva) < tam_poblacion:
            if metodo_seleccion == "torneo":
                p1 = seleccion_torneo(poblacion, aptitudes, k_torneo)
                p2 = seleccion_torneo(poblacion, aptitudes, k_torneo)
            elif metodo_seleccion == "ruleta":
                p1 = seleccion_ruleta(poblacion, aptitudes)
                p2 = seleccion_ruleta(poblacion, aptitudes)
            else:  # aptitud (rank-based)
                p1 = seleccion_aptitud(poblacion, aptitudes)
                p2 = seleccion_aptitud(poblacion, aptitudes)

            h1, h2 = cruce_ox(p1, p2, n)
            nueva += [mutar(h1, tasa_mutacion, n), mutar(h2, tasa_mutacion, n)]

        # Reemplazo
        poblacion = reemplazar_poblacion(
            poblacion, nueva[:tam_poblacion], aptitudes, elite_ratio
        )

    if mejor_global is None:
        mejor_global = poblacion[0]
        mejor_apt_global = aptitud_ind(mejor_global, n)

    conflictos_f = contar_conflictos(mejor_global, n)
    return {
        "solucion":   mejor_global,
        "aptitud":    mejor_apt_global,
        "conflictos": conflictos_f,
        "generacion": gen_mejor,
        "historial":  historial,
        "resuelto":   conflictos_f == 0,
        "tablero":    individuo_a_tablero(mejor_global, n),
    }


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 8 — UTILIDADES
# ══════════════════════════════════════════════════════════════════════

def individuo_a_tablero(individuo: List[int], n: int) -> List[List[int]]:
    """Convierte cromosoma en matriz n×n (1=reina, 0=vacío)."""
    tablero = [[0] * n for _ in range(n)]
    for col, fila in enumerate(individuo):
        if 0 <= fila < n:
            tablero[fila][col] = 1
    return tablero


def imprimir_tablero(individuo: List[int], n: int) -> str:
    """Representación ASCII del tablero. Reinas = ♛, vacío = ·"""
    sep = "  +" + "---+" * n
    lineas = [sep]
    for fila in range(n):
        linea = f"{n - fila:2d} |"
        for col in range(n):
            if col < len(individuo) and individuo[col] == fila:
                linea += " ♛ |"
            else:
                linea += " · |"
        lineas += [linea, sep]
    cols = "     " + "   ".join(chr(65 + i) for i in range(n))
    lineas.append(cols)
    return "\n".join(lineas)


def resumen_resultado(r: dict) -> str:
    estado = "✅ SOLUCIÓN PERFECTA" if r["resuelto"] else "⚠️  MEJOR APROXIMACIÓN"
    return (
        f"\n{'='*52}\n  {estado}\n{'='*52}\n"
        f"  Aptitud:    {r['aptitud']}\n"
        f"  Conflictos: {r['conflictos']}\n"
        f"  Generación: {r['generacion']}\n"
        f"  Cromosoma:  {r['solucion']}\n"
        f"{'='*52}\n"
    )


if __name__ == "__main__":
    import sys
    N  = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    NR = int(sys.argv[2]) if len(sys.argv) > 2 else N
    M  = sys.argv[3]      if len(sys.argv) > 3 else "torneo"
    print(f"🧬  N={N}  Reinas={NR}  Método={M}")
    r = algoritmo_genetico(n=N, num_reinas=NR, tam_poblacion=150,
                           max_generaciones=1000, tasa_mutacion=0.1,
                           metodo_seleccion=M)
    print(resumen_resultado(r))
    print(imprimir_tablero(r["solucion"], N))