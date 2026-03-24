"""
╔══════════════════════════════════════════════════════════════════════╗
║         N-REINAS · ALGORITMO GENÉTICO — INTERFAZ GRÁFICA            ║
║         interface.py  ·  versión 2.1                                ║
╚══════════════════════════════════════════════════════════════════════╝

Interfaz Tkinter con TODOS los parámetros ingresables por teclado.

CAMPOS CONFIGURABLES (todos con Entry de teclado):
  · Tamaño del tablero N×N
  · Número de reinas (≤ N)
  · Tamaño de la población
  · Número máximo de iteraciones (generaciones)
  · Número de intentos (corridas independientes del AG)
  · Tasa de mutación
  · k (participantes del torneo)
  · Ratio de élite
  · Método de selección: Torneo | Ruleta | Aptitud (rango)
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import time
from typing import Optional, List

# Matplotlib es opcional — la gráfica solo aparece si está instalado
try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    MPL = True
except ImportError:
    MPL = False

from genetic_nqueens import algoritmo_genetico, individuo_a_tablero


# ══════════════════════════════════════════════════════════════════════
# PALETA DE COLORES
# ══════════════════════════════════════════════════════════════════════
C = {
    "bg":       "#0f0f1a",
    "panel":    "#1a1a2e",
    "card":     "#16213e",
    "border":   "#2d2d44",
    "accent":   "#7c3aed",
    "cyan":     "#06b6d4",
    "green":    "#10b981",
    "warn":     "#f59e0b",
    "red":      "#ef4444",
    "text":     "#f1f5f9",
    "text2":    "#94a3b8",
    "text3":    "#475569",
    "sq_l":     "#e2e8f0",
    "sq_d":     "#334155",
    "queen_bg": "#7c3aed",
    "queen":    "#fbbf24",
    "conflict": "#ef4444",
}


# ══════════════════════════════════════════════════════════════════════
# HELPERS DE WIDGETS
# ══════════════════════════════════════════════════════════════════════

def _lbl(parent, text, **kw):
    return tk.Label(parent, text=text, bg=C["card"],
                    fg=C["text2"], font=("Segoe UI", 9), **kw)


def _entry(parent, var, width=12, **kw):
    """Entry ingresable por teclado con estilo oscuro."""
    e = tk.Entry(parent, textvariable=var, width=width,
                 bg=C["panel"], fg=C["text"],
                 insertbackground=C["text"],
                 relief="flat", bd=4,
                 font=("Consolas", 10), **kw)
    e.bind("<FocusIn>",  lambda ev: e.config(highlightbackground=C["accent"],
                                              highlightcolor=C["accent"],
                                              highlightthickness=1))
    e.bind("<FocusOut>", lambda ev: e.config(highlightthickness=0))
    return e


def _campo(parent, etiqueta, var, width=12):
    """Fila etiqueta + Entry ingresable por teclado."""
    f = tk.Frame(parent, bg=C["card"])
    f.pack(fill="x", padx=10, pady=3)
    _lbl(f, etiqueta).pack(anchor="w")
    _entry(f, var, width=width).pack(anchor="w", ipady=3)
    return f


def _separador(parent):
    tk.Frame(parent, bg=C["border"], height=1).pack(fill="x", padx=10, pady=6)


def _seccion(parent, titulo):
    """Bloque con título de sección."""
    exterior = tk.Frame(parent, bg=C["border"], pady=1)
    exterior.pack(fill="x", padx=0, pady=4)
    interior = tk.Frame(exterior, bg=C["card"])
    interior.pack(fill="both", padx=1, pady=1)
    tk.Label(interior, text=titulo, bg=C["card"], fg=C["cyan"],
             font=("Segoe UI", 9, "bold"), padx=10, pady=6).pack(anchor="w")
    tk.Frame(interior, bg=C["border"], height=1).pack(fill="x", padx=8)
    return interior


# ══════════════════════════════════════════════════════════════════════
# CLASE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════

class AppNReinas:
    """
    Interfaz gráfica completa para el algoritmo genético de N-Reinas.

    Diseño:
    ┌──────────────┬────────────────────────────────────┐
    │  PARÁMETROS  │  TABLERO (canvas)                  │
    │  (teclado)   │                                    │
    │  BOTONES     ├────────────────────────────────────┤
    │  PROGRESO    │  GRÁFICA DE EVOLUCIÓN              │
    │  LOG         │                                    │
    └──────────────┴────────────────────────────────────┘
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("N-Reinas · Algoritmo Genético — v2.1")
        self.root.geometry("1100x720")
        self.root.minsize(900, 600)
        self.root.configure(bg=C["bg"])

        # Variables Tkinter (StringVar para edición libre por teclado)
        self.v_n          = tk.StringVar(value="8")
        self.v_reinas     = tk.StringVar(value="8")
        self.v_pob        = tk.StringVar(value="100")
        self.v_gen        = tk.StringVar(value="500")
        self.v_intentos   = tk.StringVar(value="1")   # ← nuevo
        self.v_mut        = tk.StringVar(value="0.10")
        self.v_k          = tk.StringVar(value="3")
        self.v_elite      = tk.StringVar(value="0.10")
        self.v_metodo     = tk.StringVar(value="torneo")
        self.v_progreso   = tk.DoubleVar(value=0)
        self.v_estado     = tk.StringVar(value="Listo")

        # Estado de ejecución
        self.ejecutando      = False
        self.hilo: Optional[threading.Thread] = None
        self.historial: List[float] = []
        self.resultado       = None
        self.ultimo_params   = {}   # ← guardamos params para usarlos en _mostrar_resultado

        self._build_ui()

    # ── Construcción de la UI ────────────────────────────────────────

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg=C["accent"], height=52)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="♛  N-REINAS · ALGORITMO GENÉTICO",
                 font=("Segoe UI", 13, "bold"),
                 bg=C["accent"], fg=C["text"]).pack(side="left", padx=20, pady=10)
        tk.Label(hdr, text="Torneo · Ruleta · Aptitud (Rango)",
                 font=("Segoe UI", 9), bg=C["accent"],
                 fg="#c4b5fd").pack(side="right", padx=20)

        # Contenedor principal
        main = tk.Frame(self.root, bg=C["bg"])
        main.pack(fill="both", expand=True, padx=10, pady=8)

        # Columna izquierda (fija)
        izq = tk.Frame(main, bg=C["bg"], width=300)
        izq.pack(side="left", fill="y", padx=(0, 8))
        izq.pack_propagate(False)

        self._build_params(izq)
        self._build_buttons(izq)
        self._build_progress(izq)
        self._build_log(izq)

        # Columna derecha
        der = tk.Frame(main, bg=C["bg"])
        der.pack(side="right", fill="both", expand=True)
        self._build_board(der)
        if MPL:
            self._build_chart(der)

    def _build_params(self, parent):
        """Panel de parámetros — TODOS ingresables por teclado."""
        sec = _seccion(parent, "⚙️  Parámetros — ingresa con teclado")

        # Tablero y reinas (lado a lado)
        fila = tk.Frame(sec, bg=C["card"])
        fila.pack(fill="x", padx=10, pady=4)

        left = tk.Frame(fila, bg=C["card"])
        left.pack(side="left", fill="x", expand=True, padx=(0, 8))
        _lbl(left, "Tamaño del tablero (N×N)").pack(anchor="w")
        e_n = _entry(left, self.v_n, width=8)
        e_n.pack(anchor="w", ipady=3)
        self.v_n.trace_add("write", self._sync_reinas)

        right = tk.Frame(fila, bg=C["card"])
        right.pack(side="left", fill="x", expand=True)
        _lbl(right, "Número de reinas").pack(anchor="w")
        _entry(right, self.v_reinas, width=8).pack(anchor="w", ipady=3)

        _campo(sec, "Tamaño de la población", self.v_pob)
        _campo(sec, "Número de iteraciones (generaciones)", self.v_gen)
        _campo(sec, "Número de intentos (corridas del AG)", self.v_intentos)  # ← nuevo
        _campo(sec, "Tasa de mutación (ej: 0.05 · 0.10 · 0.20)", self.v_mut)
        _campo(sec, "k — participantes por torneo", self.v_k)
        _campo(sec, "Élite (fracción, ej: 0.10)", self.v_elite)

        _separador(sec)

        # Método de selección — 3 opciones
        _lbl(sec, "Método de selección").pack(anchor="w", padx=10, pady=(2, 4))

        metodos = [
            ("🏆  Torneo",          "torneo",
             "k participantes aleatorios; gana el de mayor aptitud."),
            ("🎡  Ruleta",          "ruleta",
             "Probabilidad ∝ aptitud (fitness proportionate)."),
            ("📊  Aptitud (Rango)", "aptitud",
             "Rank-based: probabilidad ∝ posición ordinal. Evita superindividuo."),
        ]
        self.radio_frames = {}
        for texto, valor, tooltip in metodos:
            rf = tk.Frame(sec, bg=C["card"], cursor="hand2")
            rf.pack(fill="x", padx=10, pady=2)
            rb = tk.Radiobutton(
                rf, text=texto, variable=self.v_metodo, value=valor,
                font=("Segoe UI", 9), bg=C["card"], fg=C["text"],
                activebackground=C["panel"], activeforeground=C["cyan"],
                selectcolor=C["accent"], anchor="w",
                command=lambda: self._toggle_k()
            )
            rb.pack(side="left", padx=4, pady=2)
            tk.Label(rf, text=tooltip, font=("Segoe UI", 7),
                     bg=C["card"], fg=C["text3"],
                     wraplength=200, justify="left").pack(side="left", padx=6)
            self.radio_frames[valor] = rf

    def _sync_reinas(self, *_):
        """Auto-actualiza reinas = N cuando se cambia N (si reinas > N)."""
        try:
            n = int(self.v_n.get())
            r = int(self.v_reinas.get())
            if r > n:
                self.v_reinas.set(str(n))
        except ValueError:
            pass

    def _toggle_k(self):
        """Reservado para resaltar visualmente el campo k según método."""
        pass

    def _build_buttons(self, parent):
        f = tk.Frame(parent, bg=C["bg"])
        f.pack(fill="x", pady=6)

        self.btn_run = tk.Button(
            f, text="▶  Ejecutar Algoritmo",
            command=self._ejecutar,
            font=("Segoe UI", 10, "bold"),
            bg=C["accent"], fg=C["text"],
            activebackground="#6d28d9", activeforeground=C["text"],
            relief="flat", padx=16, pady=8, cursor="hand2"
        )
        self.btn_run.pack(fill="x", pady=(0, 4))

        self.btn_stop = tk.Button(
            f, text="⏹  Detener",
            command=self._detener,
            font=("Segoe UI", 9),
            bg=C["red"], fg=C["text"],
            activebackground="#dc2626",
            relief="flat", padx=16, pady=6, cursor="hand2",
            state="disabled"
        )
        self.btn_stop.pack(fill="x")

    def _build_progress(self, parent):
        f = tk.Frame(parent, bg=C["bg"])
        f.pack(fill="x", pady=4)
        tk.Label(f, textvariable=self.v_estado,
                 font=("Segoe UI", 8), bg=C["bg"],
                 fg=C["text2"]).pack(anchor="w")
        estilo = ttk.Style()
        estilo.configure("NQ.Horizontal.TProgressbar",
                         background=C["accent"],
                         troughcolor=C["panel"])
        self.barra = ttk.Progressbar(
            f, variable=self.v_progreso, maximum=100,
            style="NQ.Horizontal.TProgressbar"
        )
        self.barra.pack(fill="x", pady=3)

    def _build_log(self, parent):
        sec = _seccion(parent, "📋  Log de ejecución")
        self.log_widget = scrolledtext.ScrolledText(
            sec, height=9, font=("Consolas", 8),
            bg=C["bg"], fg=C["text2"],
            insertbackground=C["text"],
            relief="flat", padx=6, pady=4
        )
        self.log_widget.pack(fill="both", expand=True, padx=6, pady=4)
        self.log_widget.config(state="disabled")

    def _build_board(self, parent):
        sec = _seccion(parent, "♟  Tablero de solución")
        self.canvas = tk.Canvas(sec, bg=C["panel"], highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<Configure>", lambda e: self._draw_board())
        self._draw_empty()

    def _build_chart(self, parent):
        sec = _seccion(parent, "📈  Evolución de la aptitud por generación")
        self.fig, self.ax = plt.subplots(figsize=(5, 2.4),
                                          facecolor=C["panel"])
        self.ax.set_facecolor(C["bg"])
        self.ax.tick_params(colors=C["text2"], labelsize=7)
        for spine in self.ax.spines.values():
            spine.set_color(C["border"])
        self.fig.tight_layout(pad=0.4)
        self.chart_canvas = FigureCanvasTkAgg(self.fig, master=sec)
        self.chart_canvas.get_tk_widget().pack(
            fill="both", expand=True, padx=4, pady=4)

    # ── Validación ───────────────────────────────────────────────────

    def _leer_params(self):
        """
        Lee y valida todos los parámetros del formulario.
        Retorna (dict_params, None) o (None, "mensaje_error").
        """
        errores = []

        # ── helpers locales de validación ──
        def _int(var, nombre, lo, hi):
            try:
                v = int(var.get())
                if not (lo <= v <= hi):
                    errores.append(f"{nombre}: debe estar en [{lo}, {hi}].")
                    return None
                return v
            except ValueError:
                errores.append(f"{nombre}: debe ser un número entero.")
                return None

        def _float(var, nombre, lo, hi):
            try:
                v = float(var.get())
                if not (lo <= v <= hi):
                    errores.append(f"{nombre}: debe estar en [{lo:.2f}, {hi:.2f}].")
                    return None
                return v
            except ValueError:
                errores.append(f"{nombre}: debe ser un número decimal (ej: 0.10).")
                return None

        n        = _int(self.v_n,       "Tamaño N",        1,   30)
        reinas   = _int(self.v_reinas,  "Núm. reinas",     1,   n or 30)
        pob      = _int(self.v_pob,     "Población",       2,   1000)
        gen      = _int(self.v_gen,     "Iteraciones",     1,   10000)
        intentos = _int(self.v_intentos,"Núm. intentos",   1,   100)   # ← nuevo
        mut      = _float(self.v_mut,   "Tasa mutación",   0.0, 1.0)
        k        = _int(self.v_k,       "k torneo",        2,   10)
        elite    = _float(self.v_elite, "Élite ratio",     0.0, 0.5)
        metodo   = self.v_metodo.get()

        if n is not None and reinas is not None and reinas > n:
            errores.append(f"Núm. reinas ({reinas}) no puede superar N ({n}).")

        if errores:
            return None, "\n".join(errores)

        return {
            "n":                n,
            "num_reinas":       reinas,
            "tam_poblacion":    pob,
            "max_generaciones": gen,
            "tasa_mutacion":    mut,
            "metodo_seleccion": metodo,
            "k_torneo":         k,
            "elite_ratio":      elite,
            "num_intentos":     intentos,   # ← nuevo
        }, None

    # ── Ejecución ────────────────────────────────────────────────────

    def _ejecutar(self):
        if self.ejecutando:
            return

        params, error = self._leer_params()
        if error:
            messagebox.showerror("Parámetros inválidos", error)
            return

        # Guardar params para que _mostrar_resultado pueda accederlos
        self.ultimo_params = params

        self.ejecutando = True
        self.historial  = []
        self._log_clear()
        self.btn_run.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.v_progreso.set(0)
        self.v_estado.set("⏳ Ejecutando…")

        self._log(
            f"🚀 N={params['n']} | Reinas={params['num_reinas']} | "
            f"Pob={params['tam_poblacion']} | Gen={params['max_generaciones']} | "
            f"Intentos={params['num_intentos']}", "info"
        )
        self._log(
            f"   Mutación={params['tasa_mutacion']:.2f} | "
            f"Método={params['metodo_seleccion'].upper()} | "
            f"Élite={params['elite_ratio']:.2f}"
        )
        self._log("─" * 44, "dim")

        max_gen      = params["max_generaciones"]
        num_intentos = params["num_intentos"]

        def _cb(gen, apt, conflictos, intento):
            """
            Callback de progreso — llamado desde el hilo del AG.
            Firma: (gen, apt, conflictos, intento)
            """
            # Progreso total = fracción sobre (num_intentos * max_gen)
            pct = min(99, ((intento * max_gen + gen) / (num_intentos * max_gen)) * 100)
            self.root.after(0, lambda: self.v_progreso.set(pct))

            if gen % max(1, max_gen // 25) == 0:
                color = "ok" if conflictos == 0 else None
                self._log(
                    f"  [I{intento+1}] Gen {gen:5d}  |  "
                    f"Apt: {apt:3d}  |  Conflictos: {conflictos}",
                    color
                )

        def _hilo():
            try:
                t0  = time.time()
                res = algoritmo_genetico(callback_progreso=_cb, **params)
                t   = time.time() - t0
                self.root.after(0, lambda: self._mostrar_resultado(res, t))
            except Exception as ex:
                self.root.after(0, lambda: self._mostrar_error(str(ex)))
            finally:
                self.root.after(0, self._fin_ejecucion)

        self.hilo = threading.Thread(target=_hilo, daemon=True)
        self.hilo.start()

    def _detener(self):
        self.ejecutando = False
        self.v_estado.set("⏹ Detenido por el usuario")
        self._log("⏹ Ejecución detenida.", "warn")

    def _mostrar_resultado(self, r: dict, tiempo: float):
        self.resultado = r
        self.historial = r["historial"]

        # Recuperamos num_intentos de los últimos params guardados
        num_intentos = self.ultimo_params.get("num_intentos", 1)

        estado = "✅ SOLUCIÓN PERFECTA" if r["resuelto"] else "⚠️  Mejor aproximación"
        color  = "ok" if r["resuelto"] else "warn"

        self._log("─" * 44, "dim")
        self._log(f"\n  {estado}", color)
        self._log(f"  Aptitud:         {r['aptitud']}")
        self._log(f"  Conflictos:      {r['conflictos']}")
        self._log(f"  Generación:      {r['generacion']}")
        self._log(f"  Intento ganador: {r['intento'] + 1} / {num_intentos}")
        self._log(f"  Tiempo:          {tiempo:.3f}s")
        self._log(f"  Cromosoma:       {r['solucion']}", "info")

        self.v_progreso.set(100)
        self.v_estado.set(
            f"{estado}  |  Gen {r['generacion']}  |  Intento {r['intento']+1}/{num_intentos}  |  {tiempo:.2f}s"
        )

        self._draw_board(r["solucion"])
        if MPL:
            self._draw_chart(r["historial"],
                             len(r["solucion"]) * (len(r["solucion"]) - 1) // 2)

    def _mostrar_error(self, msg: str):
        self._log(f"❌ Error: {msg}", "err")
        messagebox.showerror("Error de ejecución", msg)

    def _fin_ejecucion(self):
        self.ejecutando = False
        self.btn_run.config(state="normal")
        self.btn_stop.config(state="disabled")

    # ── Dibujo del tablero ───────────────────────────────────────────

    def _draw_empty(self):
        self.canvas.delete("all")
        self.canvas.update_idletasks()
        w = self.canvas.winfo_width() or 380
        h = self.canvas.winfo_height() or 300
        self.canvas.create_text(
            w // 2, h // 2,
            text="Ejecuta el algoritmo\npara ver la solución",
            font=("Segoe UI", 10), fill=C["text3"], justify="center"
        )

    def _draw_board(self, individuo: Optional[List[int]] = None):
        if individuo is None:
            self._draw_empty()
            return

        self.canvas.update_idletasks()
        n  = self._n_actual()
        nr = len(individuo)
        w  = self.canvas.winfo_width()
        h  = self.canvas.winfo_height()

        cell = max(14, min((w - 40) // n, (h - 40) // n, 52))
        ox   = (w - cell * n) // 2
        oy   = (h - cell * n) // 2

        self.canvas.delete("all")

        en_conflicto = set()
        for i in range(nr):
            for j in range(i + 1, nr):
                if individuo[i] == individuo[j] or \
                   abs(i - j) == abs(individuo[i] - individuo[j]):
                    en_conflicto.add(i)
                    en_conflicto.add(j)

        for row in range(n):
            for col in range(n):
                x1 = ox + col * cell
                y1 = oy + row * cell
                x2, y2 = x1 + cell, y1 + cell

                has_q = col < nr and individuo[col] == row
                is_c  = has_q and col in en_conflicto

                if is_c:
                    fill = C["conflict"]
                elif has_q:
                    fill = C["queen_bg"]
                elif (row + col) % 2 == 0:
                    fill = C["sq_l"]
                else:
                    fill = C["sq_d"]

                self.canvas.create_rectangle(x1, y1, x2, y2,
                                              fill=fill, outline=C["border"],
                                              width=1)
                if has_q:
                    fs = max(8, cell - 10)
                    self.canvas.create_text(
                        (x1 + x2) // 2, (y1 + y2) // 2,
                        text="♛", font=("Segoe UI", fs),
                        fill=C["queen"]
                    )

        if cell >= 18:
            for col in range(n):
                self.canvas.create_text(
                    ox + col * cell + cell // 2, oy - 10,
                    text=chr(65 + col), font=("Segoe UI", 7),
                    fill=C["text3"]
                )
            for row in range(n):
                self.canvas.create_text(
                    ox - 10, oy + row * cell + cell // 2,
                    text=str(n - row), font=("Segoe UI", 7),
                    fill=C["text3"]
                )

    def _n_actual(self) -> int:
        try:
            return max(1, int(self.v_n.get()))
        except ValueError:
            return 8

    # ── Gráfica de evolución ─────────────────────────────────────────

    def _draw_chart(self, historial: List[float], apt_max: int):
        if not MPL or not historial:
            return
        self.ax.clear()
        self.ax.set_facecolor(C["bg"])
        self.ax.tick_params(colors=C["text2"], labelsize=7)
        for sp in self.ax.spines.values():
            sp.set_color(C["border"])
        self.ax.plot(historial, color=C["accent"], linewidth=1.5, alpha=0.9)
        self.ax.fill_between(range(len(historial)), historial,
                              alpha=0.12, color=C["accent"])
        self.ax.axhline(y=apt_max, color=C["green"], linestyle="--",
                        linewidth=1, alpha=0.7,
                        label=f"Óptimo ({apt_max})")
        self.ax.set_xlabel("Generación", color=C["text2"], fontsize=7)
        self.ax.set_ylabel("Aptitud",    color=C["text2"], fontsize=7)
        self.ax.legend(fontsize=7, facecolor=C["panel"],
                       edgecolor=C["border"], labelcolor=C["text2"])
        self.fig.tight_layout(pad=0.4)
        self.chart_canvas.draw()

    # ── Log ──────────────────────────────────────────────────────────

    _LOG_COLORS = {
        "info": "#06b6d4",
        "ok":   "#10b981",
        "warn": "#f59e0b",
        "err":  "#ef4444",
        "dim":  "#475569",
    }

    def _log(self, msg: str, color_key: Optional[str] = None):
        def _insert():
            self.log_widget.config(state="normal")
            tag = f"t{id(msg)}{time.time()}"
            self.log_widget.insert("end", msg + "\n", tag)
            c = self._LOG_COLORS.get(color_key, C["text2"])
            self.log_widget.tag_config(tag, foreground=c)
            self.log_widget.see("end")
            self.log_widget.config(state="disabled")
        self.root.after(0, _insert)

    def _log_clear(self):
        self.log_widget.config(state="normal")
        self.log_widget.delete("1.0", "end")
        self.log_widget.config(state="disabled")


# ══════════════════════════════════════════════════════════════════════
# PUNTO DE ENTRADA
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    root = tk.Tk()
    AppNReinas(root)
    root.mainloop()