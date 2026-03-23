"""
╔══════════════════════════════════════════════════════════════════════╗
║         PROBLEMA DE LAS N-REINAS — ALGORITMO GENÉTICO               ║
║         Módulo principal: genetic_nqueens.py                         ║
╚══════════════════════════════════════════════════════════════════════╝

DESCRIPCIÓN GENERAL:
--------------------
Resuelve el problema de las N-Reinas mediante un Algoritmo Genético (AG).
El objetivo es ubicar N reinas en un tablero N×N sin que se ataquen entre sí,
es decir, sin conflictos en filas, columnas o diagonales.

REPRESENTACIÓN:
---------------
Un individuo (cromosoma) es una lista de N enteros donde el índice representa
la columna y el valor representa la fila en que está ubicada la reina.
Ejemplo para N=4: [1, 3, 0, 2] → reina en col0-fila1, col1-fila3, etc.
Esta representación garantiza que no haya conflictos de columna ni de fila
(es una permutación de 0..N-1). Solo quedan por resolver los conflictos diagonales.

FLUJO DEL ALGORITMO:
--------------------
1. Inicialización  → Crear población aleatoria de permutaciones
2. Evaluación      → Calcular aptitud (conflictos diagonales)
3. Selección       → Torneo o Ruleta para elegir padres
4. Cruce           → Cruce de Orden (OX) multipunto
5. Mutación        → Swap aleatorio con cierta probabilidad
6. Reemplazo       → Elitismo + nueva generación
7. Repetir 2-6 hasta alcanzar la solución o el máximo de generaciones
"""

import random
import math
from typing import List, Tuple, Callable, Optional


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 1: INICIALIZACIÓN DE LA POBLACIÓN
# ══════════════════════════════════════════════════════════════════════

def crear_individuo(n: int) -> List[int]:
    """
    Crea un individuo (cromosoma) como una permutación aleatoria de [0..n-1].
    
    Al ser permutación, garantizamos que no hay dos reinas en la misma fila
    ni en la misma columna. Así el espacio de búsqueda se reduce enormemente.
    
    Args:
        n: Número de reinas (y tamaño del tablero).
    
    Returns:
        Lista de n enteros únicos en [0, n-1], en orden aleatorio.
    """
    individuo = list(range(n))
    random.shuffle(individuo)
    return individuo


def inicializar_poblacion(tam_poblacion: int, n: int) -> List[List[int]]:
    """
    Genera la población inicial con `tam_poblacion` individuos distintos.
    
    Se intenta evitar duplicados exactos para mantener diversidad genética,
    aunque para N pequeño pueden existir colisiones inevitables.
    
    Args:
        tam_poblacion: Número de individuos en la población.
        n:             Tamaño del tablero (y número de reinas).
    
    Returns:
        Lista de individuos (lista de listas).
    """
    poblacion = []
    vistos = set()
    intentos = 0
    max_intentos = tam_poblacion * 10  # Evitar bucle infinito en N pequeño

    while len(poblacion) < tam_poblacion and intentos < max_intentos:
        ind = crear_individuo(n)
        clave = tuple(ind)
        if clave not in vistos:
            vistos.add(clave)
            poblacion.append(ind)
        intentos += 1

    # Si no alcanzamos el tamaño (N muy pequeño), completamos con duplicados
    while len(poblacion) < tam_poblacion:
        poblacion.append(crear_individuo(n))

    return poblacion


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 2: FUNCIÓN DE APTITUD (FITNESS)
# ══════════════════════════════════════════════════════════════════════

def contar_conflictos(individuo: List[int]) -> int:
    """
    Cuenta el número de pares de reinas en conflicto diagonal.
    
    Como la representación es una permutación, ya no hay conflictos de
    fila ni columna. Solo verificamos diagonales: dos reinas (i, individuo[i])
    y (j, individuo[j]) están en diagonal si |i - j| == |individuo[i] - individuo[j]|.
    
    Args:
        individuo: Cromosoma (permutación de filas).
    
    Returns:
        Número de pares en conflicto (0 = solución perfecta).
    """
    n = len(individuo)
    conflictos = 0
    for i in range(n):
        for j in range(i + 1, n):
            # Conflicto diagonal si diferencia de col == diferencia de fila
            if abs(i - j) == abs(individuo[i] - individuo[j]):
                conflictos += 1
    return conflictos


def aptitud(individuo: List[int]) -> float:
    """
    Calcula la aptitud de un individuo (mayor es mejor).
    
    La aptitud se define como el máximo posible de conflictos menos los
    conflictos reales. Así, aptitud máxima = 0 conflictos = solución.
    
    Máximo de conflictos posibles = C(n, 2) = n*(n-1)/2
    
    Args:
        individuo: Cromosoma a evaluar.
    
    Returns:
        Valor de aptitud en [0, n*(n-1)/2]. Mayor = mejor.
    """
    n = len(individuo)
    max_conflictos = n * (n - 1) // 2
    conflictos = contar_conflictos(individuo)
    return max_conflictos - conflictos


def es_solucion(individuo: List[int]) -> bool:
    """Verifica si el individuo es una solución perfecta (0 conflictos)."""
    return contar_conflictos(individuo) == 0


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 3: MÉTODOS DE SELECCIÓN
# ══════════════════════════════════════════════════════════════════════

def seleccion_torneo(
    poblacion: List[List[int]],
    aptitudes: List[float],
    k: int = 3
) -> List[int]:
    """
    Selección por torneo: elige k individuos al azar y retorna el mejor.
    
    El torneo simula una competencia: de k candidatos aleatorios, el que
    tenga mayor aptitud "gana" y se convierte en padre. Es eficiente y
    mantiene presión selectiva ajustable mediante k.
    
    Args:
        poblacion:  Lista de cromosomas.
        aptitudes:  Lista de aptitudes correspondientes.
        k:          Tamaño del torneo (cuántos compiten). Más grande = más presión.
    
    Returns:
        El individuo ganador del torneo.
    """
    indices = random.sample(range(len(poblacion)), min(k, len(poblacion)))
    ganador_idx = max(indices, key=lambda i: aptitudes[i])
    return poblacion[ganador_idx][:]  # Copia para no mutar el original


def seleccion_ruleta(
    poblacion: List[List[int]],
    aptitudes: List[float]
) -> List[int]:
    """
    Selección por ruleta (proporcional a la aptitud).
    
    Cada individuo tiene una probabilidad de ser seleccionado proporcional
    a su aptitud relativa. Los más aptos "ocupan más espacio en la ruleta"
    y tienen mayor probabilidad de ser elegidos.
    
    Para evitar problemas con aptitudes 0, se añade un pequeño épsilon.
    
    Args:
        poblacion:  Lista de cromosomas.
        aptitudes:  Lista de aptitudes correspondientes.
    
    Returns:
        Individuo seleccionado por ruleta.
    """
    epsilon = 1e-6
    aptitudes_adj = [a + epsilon for a in aptitudes]
    total = sum(aptitudes_adj)
    
    # Generar un punto aleatorio en [0, total]
    punto = random.uniform(0, total)
    acumulado = 0.0
    
    for individuo, apt in zip(poblacion, aptitudes_adj):
        acumulado += apt
        if acumulado >= punto:
            return individuo[:]  # Retorna copia
    
    # Fallback: retorna el último (por errores de punto flotante)
    return poblacion[-1][:]


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 4: OPERADORES DE CRUCE
# ══════════════════════════════════════════════════════════════════════

def cruce_ox(padre1: List[int], padre2: List[int]) -> Tuple[List[int], List[int]]:
    """
    Cruce de Orden (Order Crossover - OX): preserva la estructura de permutación.
    
    El OX es ideal para permutaciones porque garantiza que el hijo sea también
    una permutación válida. Funciona así:
    
    1. Seleccionar dos puntos de corte aleatorios [p1, p2].
    2. El hijo1 copia el segmento de padre1 entre p1 y p2.
    3. El resto de posiciones se rellenan con los elementos de padre2
       en el orden en que aparecen (omitiendo los ya incluidos).
    4. Se genera hijo2 de forma simétrica.
    
    Ejemplo:
        padre1 = [1, 2 | 3, 4, 5 | 6, 7]   (segmento: [3,4,5])
        padre2 = [5, 4, 6, 7, 2, 3, 1]
        hijo1  = [6, 7 | 3, 4, 5 | 2, 1]   (de padre2: 6,7,2,1 → llena resto)
    
    Args:
        padre1, padre2: Cromosomas padres.
    
    Returns:
        Tupla (hijo1, hijo2) como nuevas permutaciones válidas.
    """
    n = len(padre1)
    
    # Seleccionar dos puntos de corte
    p1, p2 = sorted(random.sample(range(n), 2))
    
    def _ox_hijo(p_a: List[int], p_b: List[int]) -> List[int]:
        """Genera un hijo a partir del segmento de p_a y el resto de p_b."""
        hijo = [None] * n
        # Copiar segmento de p_a
        hijo[p1:p2+1] = p_a[p1:p2+1]
        
        # Elementos de p_b no incluidos aún, en orden circular desde p2+1
        usados = set(p_a[p1:p2+1])
        restantes = [x for x in (p_b[p2+1:] + p_b[:p2+1]) if x not in usados]
        
        # Rellenar posiciones vacías en orden circular
        pos = [(p2 + 1 + i) % n for i in range(n - (p2 - p1 + 1))]
        for i, p in enumerate(pos):
            hijo[p] = restantes[i]
        
        return hijo
    
    hijo1 = _ox_hijo(padre1, padre2)
    hijo2 = _ox_hijo(padre2, padre1)
    return hijo1, hijo2


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 5: MUTACIÓN
# ══════════════════════════════════════════════════════════════════════

def mutar(individuo: List[int], tasa_mutacion: float) -> List[int]:
    """
    Mutación por intercambio (swap mutation).
    
    Con probabilidad `tasa_mutacion`, selecciona dos posiciones aleatorias
    del cromosoma e intercambia sus valores. Esto mantiene la propiedad de
    permutación (no introduce duplicados) y permite explorar nuevas soluciones.
    
    Se pueden aplicar múltiples swaps en un solo individuo para mayor diversidad.
    
    Args:
        individuo:      Cromosoma a mutar.
        tasa_mutacion:  Probabilidad de mutación en [0, 1].
    
    Returns:
        Cromosoma (posiblemente) mutado. Si no muta, retorna copia idéntica.
    """
    resultado = individuo[:]
    n = len(resultado)
    
    if n < 2:
        return resultado
    
    # Número de posibles swaps = al menos 1, proporcional a n
    num_swaps = max(1, int(n * tasa_mutacion))
    
    for _ in range(num_swaps):
        if random.random() < tasa_mutacion:
            i, j = random.sample(range(n), 2)
            resultado[i], resultado[j] = resultado[j], resultado[i]
    
    return resultado


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 6: REEMPLAZO GENERACIONAL (ELITISMO)
# ══════════════════════════════════════════════════════════════════════

def reemplazar_poblacion(
    poblacion_actual: List[List[int]],
    nueva_poblacion: List[List[int]],
    aptitudes_actual: List[float],
    elite_ratio: float = 0.1
) -> List[List[int]]:
    """
    Reemplazo generacional con elitismo.
    
    El elitismo preserva los mejores individuos de la generación actual para
    asegurar que la calidad nunca disminuya entre generaciones. Funciona así:
    
    1. Seleccionar el top `elite_ratio` de la población actual (élite).
    2. Completar con los individuos de la nueva generación.
    3. Si la nueva generación es menor que el tamaño objetivo, se completa
       con copias mutadas de la élite (re-diversificación).
    
    Args:
        poblacion_actual:  Población de la generación anterior.
        nueva_poblacion:   Hijos generados por cruce y mutación.
        aptitudes_actual:  Aptitudes de la población actual.
        elite_ratio:       Fracción de élite a preservar (default 10%).
    
    Returns:
        Nueva población combinada del mismo tamaño que la actual.
    """
    tam = len(poblacion_actual)
    num_elite = max(1, int(tam * elite_ratio))
    
    # Ordenar por aptitud descendente y extraer élite
    indices_ordenados = sorted(range(tam), key=lambda i: aptitudes_actual[i], reverse=True)
    elite = [poblacion_actual[i][:] for i in indices_ordenados[:num_elite]]
    
    # Combinar élite + nueva generación, truncar al tamaño original
    combinada = elite + nueva_poblacion
    return combinada[:tam]


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 7: ALGORITMO GENÉTICO PRINCIPAL
# ══════════════════════════════════════════════════════════════════════

def algoritmo_genetico(
    n: int,
    tam_poblacion: int,
    max_generaciones: int,
    tasa_mutacion: float,
    metodo_seleccion: str = "torneo",
    k_torneo: int = 3,
    elite_ratio: float = 0.1,
    callback_progreso: Optional[Callable] = None
) -> dict:
    """
    Algoritmo Genético completo para el problema de N-Reinas.
    
    FLUJO COMPLETO:
    ───────────────
    Gen 0: Población inicial aleatoria
    Gen 1..max:
        1. Evaluar aptitud de cada individuo
        2. Verificar si existe solución perfecta → terminar
        3. Seleccionar pares de padres (torneo o ruleta)
        4. Cruzar padres con OX para generar hijos
        5. Mutar hijos con probabilidad tasa_mutacion
        6. Reemplazar población (élite + nuevos hijos)
    
    Args:
        n:                   Tamaño del tablero (N×N) y número de reinas.
        tam_poblacion:       Número de individuos por generación.
        max_generaciones:    Límite máximo de iteraciones.
        tasa_mutacion:       Probabilidad de mutación [0, 1].
        metodo_seleccion:    "torneo" o "ruleta".
        k_torneo:            Tamaño del torneo (solo aplica si método=torneo).
        elite_ratio:         Fracción de élite a preservar entre generaciones.
        callback_progreso:   Función(gen, mejor_aptitud, conflictos) opcional.
    
    Returns:
        Diccionario con:
            - solucion:      Mejor individuo encontrado.
            - aptitud:       Aptitud del mejor individuo.
            - conflictos:    Conflictos del mejor individuo (0 = solución perfecta).
            - generacion:    Generación en que se encontró la mejor solución.
            - historial:     Lista de mejores aptitudes por generación.
            - resuelto:      True si se encontró solución perfecta.
            - tablero:       Representación matricial del tablero final.
    """
    # Validaciones
    if n < 1:
        raise ValueError("N debe ser al menos 1.")
    if tam_poblacion < 2:
        raise ValueError("La población debe tener al menos 2 individuos.")
    if not (0.0 <= tasa_mutacion <= 1.0):
        raise ValueError("La tasa de mutación debe estar en [0, 1].")
    if metodo_seleccion not in ("torneo", "ruleta"):
        raise ValueError("Método de selección debe ser 'torneo' o 'ruleta'.")
    
    # ── Inicialización ──────────────────────────────────────────────
    poblacion = inicializar_poblacion(tam_poblacion, n)
    historial = []
    mejor_global = None
    mejor_aptitud_global = -1
    generacion_mejor = 0
    
    # Aptitud máxima posible (0 conflictos)
    aptitud_maxima = n * (n - 1) // 2
    
    for gen in range(max_generaciones):
        
        # ── Evaluación ──────────────────────────────────────────────
        aptitudes = [aptitud(ind) for ind in poblacion]
        
        # Mejor individuo de esta generación
        mejor_idx = max(range(len(poblacion)), key=lambda i: aptitudes[i])
        mejor_gen = poblacion[mejor_idx]
        mejor_apt_gen = aptitudes[mejor_idx]
        
        # Actualizar mejor global
        if mejor_apt_gen > mejor_aptitud_global:
            mejor_global = mejor_gen[:]
            mejor_aptitud_global = mejor_apt_gen
            generacion_mejor = gen
        
        historial.append(mejor_apt_gen)
        
        # Notificar progreso
        conflictos_mejor = aptitud_maxima - mejor_apt_gen
        if callback_progreso:
            callback_progreso(gen, mejor_apt_gen, conflictos_mejor)
        
        # ── Verificar solución perfecta ─────────────────────────────
        if es_solucion(mejor_gen):
            mejor_global = mejor_gen[:]
            mejor_aptitud_global = mejor_apt_gen
            generacion_mejor = gen
            break
        
        # ── Generación de nueva población ───────────────────────────
        nueva_poblacion = []
        
        while len(nueva_poblacion) < tam_poblacion:
            # Selección de padres
            if metodo_seleccion == "torneo":
                padre1 = seleccion_torneo(poblacion, aptitudes, k_torneo)
                padre2 = seleccion_torneo(poblacion, aptitudes, k_torneo)
            else:
                padre1 = seleccion_ruleta(poblacion, aptitudes)
                padre2 = seleccion_ruleta(poblacion, aptitudes)
            
            # Cruce OX
            hijo1, hijo2 = cruce_ox(padre1, padre2)
            
            # Mutación
            hijo1 = mutar(hijo1, tasa_mutacion)
            hijo2 = mutar(hijo2, tasa_mutacion)
            
            nueva_poblacion.extend([hijo1, hijo2])
        
        # Recortar si generamos de más
        nueva_poblacion = nueva_poblacion[:tam_poblacion]
        
        # ── Reemplazo con elitismo ──────────────────────────────────
        poblacion = reemplazar_poblacion(poblacion, nueva_poblacion, aptitudes, elite_ratio)
    
    # Si no encontramos solución perfecta, usar el mejor global
    if mejor_global is None:
        mejor_global = poblacion[0]
        mejor_aptitud_global = aptitud(mejor_global)
    
    conflictos_finales = contar_conflictos(mejor_global)
    resuelto = conflictos_finales == 0
    
    return {
        "solucion":    mejor_global,
        "aptitud":     mejor_aptitud_global,
        "conflictos":  conflictos_finales,
        "generacion":  generacion_mejor,
        "historial":   historial,
        "resuelto":    resuelto,
        "tablero":     individuo_a_tablero(mejor_global)
    }


# ══════════════════════════════════════════════════════════════════════
# SECCIÓN 8: UTILIDADES DE VISUALIZACIÓN
# ══════════════════════════════════════════════════════════════════════

def individuo_a_tablero(individuo: List[int]) -> List[List[int]]:
    """
    Convierte un cromosoma en una matriz 2D del tablero.
    
    La matriz tiene 1 donde hay una reina y 0 en casillas vacías.
    Fila i, columna individuo[i] → reina.
    
    Args:
        individuo: Cromosoma (permutación de filas).
    
    Returns:
        Matriz n×n con 0s y 1s.
    """
    n = len(individuo)
    tablero = [[0] * n for _ in range(n)]
    for col, fila in enumerate(individuo):
        tablero[fila][col] = 1
    return tablero


def imprimir_tablero(individuo: List[int]) -> str:
    """
    Genera una representación visual ASCII del tablero.
    
    Usa '♛' para las reinas y '·' para las casillas vacías.
    Alterna colores de casilla con '[' y ']' para mayor legibilidad.
    
    Args:
        individuo: Cromosoma a visualizar.
    
    Returns:
        String con el tablero en ASCII art.
    """
    n = len(individuo)
    lineas = []
    separador = "  +" + ("---+" * n)
    lineas.append(separador)
    
    for fila in range(n):
        linea = f"{n - fila} |"
        for col in range(n):
            if individuo[col] == fila:
                linea += " ♛ |"
            else:
                linea += " · |"
        lineas.append(linea)
        lineas.append(separador)
    
    # Etiquetas de columnas
    cols = "    " + "   ".join(chr(65 + i) for i in range(n))
    lineas.append(cols)
    
    return "\n".join(lineas)


def resumen_resultado(resultado: dict) -> str:
    """Genera un resumen textual del resultado del algoritmo genético."""
    estado = "✅ SOLUCIÓN ENCONTRADA" if resultado["resuelto"] else "⚠️  MEJOR APROXIMACIÓN"
    return (
        f"\n{'='*50}\n"
        f"  {estado}\n"
        f"{'='*50}\n"
        f"  Aptitud:      {resultado['aptitud']}\n"
        f"  Conflictos:   {resultado['conflictos']}\n"
        f"  Generación:   {resultado['generacion']}\n"
        f"  Cromosoma:    {resultado['solucion']}\n"
        f"{'='*50}\n"
    )


# ══════════════════════════════════════════════════════════════════════
# PUNTO DE ENTRADA PARA PRUEBA DIRECTA
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🧬 N-Reinas · Algoritmo Genético")
    print("-" * 40)
    
    N = 8
    resultado = algoritmo_genetico(
        n=N,
        tam_poblacion=100,
        max_generaciones=1000,
        tasa_mutacion=0.1,
        metodo_seleccion="torneo",
        callback_progreso=lambda g, a, c: print(f"  Gen {g:4d} | Aptitud: {a} | Conflictos: {c}")
        if g % 50 == 0 else None
    )
    
    print(resumen_resultado(resultado))
    print(imprimir_tablero(resultado["solucion"]))
