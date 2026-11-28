# Universidad: Instituto Tecnológico Superior de Progreso
# Carrera: Ingeniería en Sistemas Computacionales
# Asignatura: Graficación
# Alumno: Cauich Pat Pedro Antonio

"""
Módulo 1: diseño vectorial mediante curvas cúbicas de Bézier y extrusión a 3D.
Evalúa el polinomio de Bernstein de forma matricial con NumPy y genera
vértices homogéneos 3D [x, y, z, 1] junto con sus aristas conectadas.
"""

import sys
import tkinter as tk
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageDraw
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# Colores y tipografía minimalista
COLOR_FONDO = "#FAFAFC"
COLOR_TARJETA = "#FFFFFF"
COLOR_BORDE = "#E5E7EB"
COLOR_BOTON = "#F0F0F4"
COLOR_BOTON_HOVER = "#E4E4EA"
COLOR_ACENTO = "#9067C6"
COLOR_ACENTO_HOVER = "#7E52BC"
COLOR_ACENTO_SUAVE = "#F1EDF9"
COLOR_TEXTO = "#1D1D1F"
COLOR_TEXTO_SUAVE = "#6E6E73"
COLOR_DESHABILITADO = "#D1D5DB"

FUENTE_SANS = (
    ".AppleSystemUIFont"
    if sys.platform == "darwin"
    else ("Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans")
)
FUENTE_MONO = (
    "Menlo"
    if sys.platform == "darwin"
    else ("Consolas" if sys.platform.startswith("win") else "DejaVu Sans Mono")
)


_CACHE_ICONOS: dict[tuple[str, str, int], ctk.CTkImage] = {}


def crear_icono(tipo: str, color: str, tamano: int = 16) -> ctk.CTkImage:
    """Dibuja un ícono vectorial en memoria y lo guarda en caché para reutilizarlo."""
    clave = (tipo, color, tamano)
    if clave in _CACHE_ICONOS:
        return _CACHE_ICONOS[clave]

    s = 144
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    stroke = max(8, round(s * 0.088))

    def round_line(p1, p2, w):
        draw.line([p1, p2], fill=color, width=w)
        r = w / 2.0
        draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill=color)
        draw.ellipse([p2[0] - r, p2[1] - r, p2[0] + r, p2[1] + r], fill=color)

    if tipo == "deshacer":
        # Ícono de deshacer (flecha curva hacia la izquierda)
        y_stem = s * 0.35
        x_tip = s * 0.18
        barb = s * 0.23
        r_arc = s * 0.22
        cx = s * 0.56
        cy = y_stem + r_arc
        y_bot = cy + r_arc

        round_line((x_tip, y_stem), (x_tip + barb * 0.72, y_stem - barb * 0.72), stroke)
        round_line((x_tip, y_stem), (x_tip + barb * 0.72, y_stem + barb * 0.72), stroke)
        round_line((x_tip, y_stem), (cx, y_stem), stroke)
        pts_arc = [
            (cx + r_arc * np.cos(np.radians(deg)), cy + r_arc * np.sin(np.radians(deg)))
            for deg in np.linspace(270, 450, 40)
        ]
        for i in range(len(pts_arc) - 1):
            round_line(pts_arc[i], pts_arc[i + 1], stroke)
        round_line((cx, y_bot), (s * 0.44, y_bot), stroke)

    elif tipo == "rehacer":
        # Ícono de rehacer (espejo horizontal de deshacer)
        img_base = crear_icono("deshacer", color, tamano).cget("light_image")
        img = img_base.transpose(Image.FLIP_LEFT_RIGHT)

    elif tipo == "limpiar":
        # Ícono de papelera
        hw = s * 0.28
        hx0 = (s - hw) / 2
        hx1 = hx0 + hw
        hy0 = s * 0.10
        hy1 = s * 0.24
        r_h = s * 0.05

        round_line((hx0 + r_h, hy0), (hx1 - r_h, hy0), stroke)
        round_line((hx0, hy0 + r_h), (hx0, hy1), stroke)
        round_line((hx1, hy0 + r_h), (hx1, hy1), stroke)
        for deg in np.linspace(180, 270, 10):
            rad = np.radians(deg)
            pt = (hx0 + r_h + r_h * np.cos(rad), hy0 + r_h + r_h * np.sin(rad))
            draw.ellipse([pt[0] - stroke / 2, pt[1] - stroke / 2, pt[0] + stroke / 2, pt[1] + stroke / 2], fill=color)
        for deg in np.linspace(270, 360, 10):
            rad = np.radians(deg)
            pt = (hx1 - r_h + r_h * np.cos(rad), hy0 + r_h + r_h * np.sin(rad))
            draw.ellipse([pt[0] - stroke / 2, pt[1] - stroke / 2, pt[0] + stroke / 2, pt[1] + stroke / 2], fill=color)

        lw = s * 0.74
        lx0 = (s - lw) / 2
        lx1 = lx0 + lw
        ly = s * 0.24
        round_line((lx0, ly), (lx1, ly), stroke)

        by0 = ly + stroke * 0.5
        by1 = s * 0.90
        tw = s * 0.58
        bw = s * 0.48
        tx0 = (s - tw) / 2
        tx1 = tx0 + tw
        bx0 = (s - bw) / 2
        bx1 = bx0 + bw
        r_bot = s * 0.08
        round_line((tx0, by0), (bx0, by1 - r_bot), stroke)
        round_line((tx1, by0), (bx1, by1 - r_bot), stroke)
        round_line((bx0 + r_bot, by1), (bx1 - r_bot, by1), stroke)
        for deg in np.linspace(90, 180, 12):
            rad = np.radians(deg)
            pt = (bx0 + r_bot + r_bot * np.cos(rad), by1 - r_bot + r_bot * np.sin(rad))
            draw.ellipse([pt[0] - stroke / 2, pt[1] - stroke / 2, pt[0] + stroke / 2, pt[1] + stroke / 2], fill=color)
        for deg in np.linspace(0, 90, 12):
            rad = np.radians(deg)
            pt = (bx1 - r_bot + r_bot * np.cos(rad), by1 - r_bot + r_bot * np.sin(rad))
            draw.ellipse([pt[0] - stroke / 2, pt[1] - stroke / 2, pt[0] + stroke / 2, pt[1] + stroke / 2], fill=color)

        rib_y0 = s * 0.38
        rib_y1 = s * 0.76
        rib_w = round(stroke * 0.85)
        cx = s * 0.50
        sp = s * 0.125
        for rx in [cx - sp, cx, cx + sp]:
            round_line((rx, rib_y0), (rx, rib_y1), rib_w)

    elif tipo == "extruir":
        # Ícono de cubo 3D
        draw.polygon(
            [
                (s * 0.50, s * 0.14),
                (s * 0.84, s * 0.32),
                (s * 0.84, s * 0.68),
                (s * 0.50, s * 0.86),
                (s * 0.16, s * 0.68),
                (s * 0.16, s * 0.32),
            ],
            outline=color,
            width=stroke,
        )
        round_line((s * 0.16, s * 0.32), (s * 0.50, s * 0.50), stroke)
        round_line((s * 0.50, s * 0.50), (s * 0.84, s * 0.32), stroke)
        round_line((s * 0.50, s * 0.50), (s * 0.50, s * 0.86), stroke)

    elif tipo == "volver":
        # Ícono de flecha izquierda
        round_line((s * 0.22, s * 0.50), (s * 0.78, s * 0.50), stroke)
        round_line((s * 0.46, s * 0.24), (s * 0.22, s * 0.50), stroke)
        round_line((s * 0.46, s * 0.76), (s * 0.22, s * 0.50), stroke)

    elif tipo == "reiniciar":
        # Ícono de reiniciar
        cx, cy, r_arc = s * 0.50, s * 0.52, s * 0.30
        draw.arc([cx - r_arc, cy - r_arc, cx + r_arc, cy + r_arc], start=40, end=310, fill=color, width=stroke)
        draw.polygon([(s * 0.62, s * 0.08), (s * 0.84, s * 0.22), (s * 0.66, s * 0.36)], fill=color)

    elif tipo == "capturar":
        # Ícono de cámara
        draw.rounded_rectangle(
            [s * 0.12, s * 0.26, s * 0.88, s * 0.80], radius=s * 0.12, outline=color, width=stroke
        )
        draw.polygon(
            [(s * 0.34, s * 0.26), (s * 0.41, s * 0.14), (s * 0.59, s * 0.14), (s * 0.66, s * 0.26)],
            fill=color,
        )
        draw.ellipse([s * 0.36, s * 0.39, s * 0.64, s * 0.67], outline=color, width=stroke)
        draw.ellipse([s * 0.72, s * 0.36, s * 0.78, s * 0.42], fill=color)

    elif tipo == "guardar":
        # Ícono de guardar archivo
        round_line((s * 0.50, s * 0.14), (s * 0.50, s * 0.58), stroke)
        draw.polygon([(s * 0.32, s * 0.44), (s * 0.50, s * 0.62), (s * 0.68, s * 0.44)], fill=color)
        round_line((s * 0.20, s * 0.52), (s * 0.20, s * 0.82), stroke)
        round_line((s * 0.20, s * 0.82), (s * 0.80, s * 0.82), stroke)
        round_line((s * 0.80, s * 0.82), (s * 0.80, s * 0.52), stroke)

    elif tipo == "salir":
        # Ícono de cerrar
        round_line((s * 0.26, s * 0.26), (s * 0.74, s * 0.74), stroke)
        round_line((s * 0.74, s * 0.26), (s * 0.26, s * 0.74), stroke)

    ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(tamano, tamano))
    _CACHE_ICONOS[clave] = ctk_img
    return ctk_img


_crear_icono = crear_icono


_CACHE_BERNSTEIN: dict[int, np.ndarray] = {}


def obtener_matriz_bernstein(num_muestras: int = 17) -> np.ndarray:
    """Calcula y guarda en caché la matriz cúbica de Bernstein (N, 4)."""
    matriz = _CACHE_BERNSTEIN.get(num_muestras)
    if matriz is None:
        t = np.linspace(0.0, 1.0, num_muestras, dtype=np.float64)[:, None]
        u = 1.0 - t
        matriz = np.hstack((u**3, 3.0 * (u**2) * t, 3.0 * u * (t**2), t**3))
        _CACHE_BERNSTEIN[num_muestras] = matriz
    return matriz


def evaluar_bezier_cubica(puntos_control: np.ndarray, num_muestras: int = 17) -> np.ndarray:
    """
    Evalúa una curva cúbica de Bézier con el polinomio de Bernstein de grado 3.
    Recibe un arreglo (4, 2) y retorna los puntos (num_muestras, 2).
    """
    pts = np.asarray(puntos_control, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError("Se requieren exactamente 4 puntos de control (4, 2).")

    matriz_bernstein = obtener_matriz_bernstein(num_muestras)
    return np.dot(matriz_bernstein, pts)


def evaluar_contorno_bezier(
    puntos_control: np.ndarray,
    cerrar: bool = False,
    num_muestras: int = 17,
) -> np.ndarray:
    """
    Evalúa múltiples curvas cúbicas de Bézier conectadas C0 de forma vectorizada.
    Si cerrar=True, completa el tramo final hacia P0 sin duplicar vértices de unión.
    """
    pts = np.asarray(puntos_control, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 4:
        return np.empty((0, 2), dtype=np.float64)

    num_curvas = (len(pts) - 1) // 3
    # Agrupa los puntos de control de 4 en 4 para cada curva
    indices_inicio = (np.arange(num_curvas, dtype=np.intp) * 3)[:, None]
    desplazamientos = np.arange(4, dtype=np.intp)[None, :]
    bloques = pts[indices_inicio + desplazamientos]  # Dimensión (K, 4, 2)

    if cerrar:
        primero = pts[0]
        idx_ancla = 3 * num_curvas
        ultimo = pts[idx_ancla]
        sobrantes = len(pts) - 1 - idx_ancla

        if sobrantes == 1:
            c1 = pts[idx_ancla + 1]
            c2 = 0.5 * (c1 + primero)
            tramo_cierre = np.array([[ultimo, c1, c2, primero]], dtype=np.float64)
            bloques = np.concatenate((bloques, tramo_cierre), axis=0)
        elif sobrantes == 2:
            c1 = pts[idx_ancla + 1]
            c2 = pts[idx_ancla + 2]
            tramo_cierre = np.array([[ultimo, c1, c2, primero]], dtype=np.float64)
            bloques = np.concatenate((bloques, tramo_cierre), axis=0)
        elif np.linalg.norm(ultimo - primero) >= 1e-5:
            c1 = (2.0 * ultimo + primero) / 3.0
            c2 = (ultimo + 2.0 * primero) / 3.0
            tramo_cierre = np.array([[ultimo, c1, c2, primero]], dtype=np.float64)
            bloques = np.concatenate((bloques, tramo_cierre), axis=0)

    # Evalúa todas las curvas a la vez con la matriz de Bernstein guardada en caché
    matriz_bernstein = obtener_matriz_bernstein(num_muestras)
    curvas = np.matmul(matriz_bernstein, bloques)  # Dimensión (K, M, 2)

    if cerrar:
        return curvas[:, :-1, :].reshape(-1, 2)

    if curvas.shape[0] == 1:
        return curvas[0]

    resto = curvas[1:, 1:, :].reshape(-1, 2)
    return np.vstack((curvas[0], resto))


def extruir_contorno_3d(
    puntos_2d: np.ndarray,
    z_fondo: float = -1.0,
    z_frente: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convierte un contorno 2D en una malla sólida 3D extruida entre z_fondo y z_frente.
    Retorna vertices_3d (4, 2N) en coordenadas homogéneas [x, y, z, 1] y aristas (3N, 2).
    """
    pts = np.asarray(puntos_2d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("Se requieren al menos 3 puntos 2D para extruir en 3D.")

    # Centrar la figura en (0, 0) y escalar proporcionalmente respecto a Z [-1, +1]
    min_xy = np.min(pts, axis=0)
    max_xy = np.max(pts, axis=0)
    centro = 0.5 * (min_xy + max_xy)
    centrados = pts - centro

    semirango = float(np.max(0.5 * (max_xy - min_xy)))
    if semirango > 1e-8:
        centrados = centrados * (2.2 / semirango)

    n = centrados.shape[0]
    unos = np.ones(n, dtype=np.float64)

    # Duplicar los N puntos en los planos z = -1 y z = +1 con W = 1
    plano_fondo = np.column_stack((centrados, np.full(n, z_fondo, dtype=np.float64), unos))
    plano_frente = np.column_stack((centrados, np.full(n, z_frente, dtype=np.float64), unos))
    vertices_3d = np.vstack((plano_fondo, plano_frente)).T  # Dimensión (4, 2N)

    # Une el contorno trasero, el frontal y las aristas que dan profundidad
    idx = np.arange(n, dtype=np.intp)
    sig = (idx + 1) % n
    aristas_fondo = np.column_stack((idx, sig))
    aristas_frente = np.column_stack((idx + n, sig + n))
    aristas_laterales = np.column_stack((idx, idx + n))
    aristas = np.vstack((aristas_fondo, aristas_frente, aristas_laterales))

    return vertices_3d, aristas


def ejecutar_paso_bezier(
    ventana: ctk.CTk | None = None,
    puntos_iniciales: list[list[float]] | None = None,
    puntos_guardados: list[list[float]] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Abre el lienzo interactivo de curvas de Bézier con Matplotlib y retorna
    (vertices_3d, aristas) al extruir, o (None, None) si se cierra la ventana.
    Permite restaurar puntos_iniciales y registrar los puntos en puntos_guardados.
    """
    es_propia = ventana is None
    if es_propia:
        ctk.set_appearance_mode("light")
        ventana = ctk.CTk()
        ventana.title("Generador de logotipo 3D — Diseño vectorial")
        ventana.geometry("1240x760")
        ventana.minsize(1020, 640)
        ventana.configure(fg_color=COLOR_FONDO)

    resultado: dict[str, np.ndarray | None] = {"vertices": None, "aristas": None}
    puntos_control: list[list[float]] = (
        [list(p) for p in puntos_iniciales] if puntos_iniciales else []
    )
    puntos_deshechos: list[list[float]] = []
    finalizado = tk.BooleanVar(master=ventana, value=False)

    marco_raiz = ctk.CTkFrame(ventana, fg_color=COLOR_FONDO, corner_radius=0)
    marco_raiz.pack(fill="both", expand=True)

    # Tarjeta principal
    tarjeta_unificada = ctk.CTkFrame(
        marco_raiz,
        fg_color=COLOR_TARJETA,
        corner_radius=20,
        border_width=1,
        border_color=COLOR_BORDE,
    )
    tarjeta_unificada.pack(fill="both", expand=True, padx=18, pady=16)

    # Cabecera superior
    cabecera_tarjeta = ctk.CTkFrame(tarjeta_unificada, fg_color="transparent", height=50)
    cabecera_tarjeta.pack(side="top", fill="x", padx=18, pady=(14, 4))
    cabecera_tarjeta.pack_propagate(False)

    lado_izq = ctk.CTkFrame(cabecera_tarjeta, fg_color="transparent")
    lado_izq.pack(side="left", fill="y")

    ctk.CTkLabel(
        lado_izq,
        text="Paso 1: Diseño",
        font=(FUENTE_SANS, 15, "bold"),
        text_color=COLOR_TEXTO,
    ).pack(side="left", pady=8)

    lado_der = ctk.CTkFrame(cabecera_tarjeta, fg_color="transparent")
    lado_der.pack(side="right", fill="y")

    ico_deshacer = _crear_icono("deshacer", COLOR_TEXTO, 18)
    ico_rehacer = _crear_icono("rehacer", COLOR_TEXTO, 18)
    ico_limpiar = _crear_icono("limpiar", COLOR_TEXTO, 18)

    # Área del eje dentro del lienzo
    AX_RECT = [0.02, 0.02, 0.96, 0.96]

    # Lienzo Matplotlib
    fig = Figure(figsize=(8.0, 5.0), dpi=100, facecolor=COLOR_TARJETA)
    ax = fig.add_axes(AX_RECT)

    canvas_mpl = FigureCanvasTkAgg(fig, master=tarjeta_unificada)
    widget_canvas = canvas_mpl.get_tk_widget()
    widget_canvas.pack(fill="both", expand=True, padx=14, pady=(4, 12))

    def actualizar_lienzo():
        """Redibuja la cuadrícula, el polígono de control y las curvas de Bézier."""
        ax.cla()
        ax.set_facecolor("#FFFFFF")

        # Cuadrícula de trabajo de 1x1
        ax.set_xlim(-8.0, 8.0)
        ax.set_ylim(-4.0, 4.0)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="-", linewidth=0.6, color="#EDEFF5")
        ax.axhline(0.0, color="#CBD0DE", linewidth=0.9)
        ax.axvline(0.0, color="#CBD0DE", linewidth=0.9)
        ax.tick_params(
            bottom=False,
            left=False,
            labelbottom=False,
            labelleft=False,
        )
        for espina in ax.spines.values():
            espina.set_color("#E2E4EC")
            espina.set_linewidth(1.2)

        n_pts = len(puntos_control)
        num_curvas = max(0, (n_pts - 1) // 3) if n_pts >= 4 else 0

        if n_pts > 0:
            arr = np.array(puntos_control, dtype=np.float64)

            # Polígono de control punteado
            ax.plot(arr[:, 0], arr[:, 1], "--", color="#C4C6D0", linewidth=1.2, zorder=2)

            # Curvas cúbicas evaluadas manualmente con Bernstein
            if n_pts >= 4:
                curva_2d = evaluar_contorno_bezier(arr, cerrar=False, num_muestras=22)
                ax.plot(curva_2d[:, 0], curva_2d[:, 1], color=COLOR_ACENTO, linewidth=2.8, zorder=3)

            # Separar puntos ancla (múltiplos de 3) y manejadores intermedios
            indices = np.arange(n_pts)
            es_ancla = (indices % 3) == 0
            if np.any(~es_ancla):
                ax.scatter(arr[~es_ancla, 0], arr[~es_ancla, 1], color="#B39DDB", s=42, zorder=4)
            if np.any(es_ancla):
                ax.scatter(arr[es_ancla, 0], arr[es_ancla, 1], color=COLOR_ACENTO_HOVER, s=62, zorder=5)

            for idx_p, (px, py) in enumerate(arr):
                ax.annotate(
                    f"P{idx_p}",
                    (px, py),
                    textcoords="offset points",
                    xytext=(6, 6),
                    fontsize=8,
                    color=COLOR_TEXTO_SUAVE,
                )

            # Anillo en P0 para indicar el cierre
            if n_pts >= 6:
                ax.scatter([arr[0, 0]], [arr[0, 1]], s=240, facecolors="none", edgecolors="#9067C6", linewidths=1.3, zorder=4)

        if n_pts < 7:
            btn_extruir.configure(
                state="disabled",
                text="Coloca mínimo 7 puntos",
                fg_color=COLOR_BOTON,
                text_color_disabled=COLOR_TEXTO_SUAVE,
                width=192,
            )
        else:
            btn_extruir.configure(
                state="normal",
                text="Extruir en 3D",
                fg_color=COLOR_ACENTO,
                text_color="#FFFFFF",
                width=192,
            )

        canvas_mpl.draw_idle()

    # Estado del arrastre: índice del punto movido y anclas unidas a P0
    arrastre: dict[str, int | list[int] | None] = {"indice": None, "unidos": []}

    def al_hacer_clic(event):
        if event.inaxes != ax or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return

        x = float(np.clip(event.xdata, -8.0, 8.0))
        y = float(np.clip(event.ydata, -4.0, 4.0))

        # Cerrar sobre P0 tiene prioridad sobre arrastrarlo cuando toca un ancla final
        cierra_en_p0 = (
            len(puntos_control) >= 6
            and len(puntos_control) % 3 == 0
            and np.hypot(x - puntos_control[0][0], y - puntos_control[0][1]) < 0.45
        )
        if cierra_en_p0:
            puntos_deshechos.clear()
            puntos_control.append(list(puntos_control[0]))
            actualizar_lienzo()
            return

        # Si el clic cae cerca de un punto existente, se arrastra en lugar de agregar uno nuevo
        if puntos_control:
            arr = np.array(puntos_control, dtype=np.float64)
            distancias = np.hypot(arr[:, 0] - x, arr[:, 1] - y)
            idx_cercano = int(np.argmin(distancias))
            if distancias[idx_cercano] < 0.45:
                # Al mover P0 también se mueven las anclas que cierran sobre él
                idx = np.arange(len(arr))
                coinciden = (idx > 0) & (idx % 3 == 0) & (np.hypot(*(arr - arr[0]).T) < 1e-9)
                arrastre["indice"] = idx_cercano
                arrastre["unidos"] = idx[coinciden].tolist() if idx_cercano == 0 else []
                return

        puntos_deshechos.clear()
        puntos_control.append([x, y])
        actualizar_lienzo()

    def al_mover_raton(event):
        idx = arrastre["indice"]
        if idx is None or event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        nuevo = [float(np.clip(event.xdata, -8.0, 8.0)), float(np.clip(event.ydata, -4.0, 4.0))]
        puntos_control[idx] = nuevo
        for idx_unido in arrastre["unidos"]:
            puntos_control[idx_unido] = list(nuevo)
        actualizar_lienzo()

    def al_soltar_raton(_event):
        idx = arrastre["indice"]
        arrastre["indice"] = None
        arrastre["unidos"] = []
        if idx is None:
            return
        # Volver a cerrar sobre P0 si un ancla final se suelta cerca de él
        if idx >= 6 and idx % 3 == 0:
            p0 = puntos_control[0]
            px, py = puntos_control[idx]
            if np.hypot(px - p0[0], py - p0[1]) < 0.45:
                puntos_control[idx] = list(p0)
        actualizar_lienzo()

    # Acciones de los botones y cierre
    def accion_deshacer():
        if puntos_control:
            puntos_deshechos.append(puntos_control.pop())
            actualizar_lienzo()

    def accion_rehacer():
        if puntos_deshechos:
            puntos_control.append(puntos_deshechos.pop())
            actualizar_lienzo()

    def accion_limpiar():
        puntos_control.clear()
        puntos_deshechos.clear()
        actualizar_lienzo()

    def accion_extruir(_event=None):
        """Evalúa el contorno cerrado y genera la malla 3D."""
        if len(puntos_control) < 7:
            return
        arr = np.array(puntos_control, dtype=np.float64)
        contorno_cerrado = evaluar_contorno_bezier(arr, cerrar=True, num_muestras=17)
        vertices_3d, aristas = extruir_contorno_3d(contorno_cerrado, z_fondo=-1.0, z_frente=1.0)
        resultado["vertices"] = vertices_3d
        resultado["aristas"] = aristas
        if puntos_guardados is not None:
            puntos_guardados.clear()
            puntos_guardados.extend([list(p) for p in puntos_control])
        finalizado.set(True)

    def al_cerrar():
        resultado["vertices"] = None
        resultado["aristas"] = None
        finalizado.set(True)

    # Botones de la barra superior
    btn_deshacer = ctk.CTkButton(
        lado_der,
        text="",
        image=ico_deshacer,
        width=42,
        height=38,
        corner_radius=19,
        fg_color=COLOR_BOTON,
        hover_color=COLOR_BOTON_HOVER,
        command=accion_deshacer,
    )
    btn_deshacer.pack(side="left", padx=(0, 8), pady=6)

    btn_rehacer = ctk.CTkButton(
        lado_der,
        text="",
        image=ico_rehacer,
        width=42,
        height=38,
        corner_radius=19,
        fg_color=COLOR_BOTON,
        hover_color=COLOR_BOTON_HOVER,
        command=accion_rehacer,
    )
    btn_rehacer.pack(side="left", padx=(0, 8), pady=6)

    btn_limpiar = ctk.CTkButton(
        lado_der,
        text="",
        image=ico_limpiar,
        width=42,
        height=38,
        corner_radius=19,
        fg_color=COLOR_BOTON,
        hover_color=COLOR_BOTON_HOVER,
        command=accion_limpiar,
    )
    btn_limpiar.pack(side="left", padx=(0, 10), pady=6)

    btn_extruir = ctk.CTkButton(
        lado_der,
        text="Coloca mínimo 7 puntos",
        anchor="center",
        width=192,
        height=38,
        corner_radius=19,
        fg_color=COLOR_BOTON,
        hover_color=COLOR_ACENTO_HOVER,
        text_color=COLOR_TEXTO_SUAVE,
        text_color_disabled=COLOR_TEXTO_SUAVE,
        font=(FUENTE_SANS, 12, "bold"),
        state="disabled",
        command=accion_extruir,
    )
    btn_extruir.pack(side="left", pady=6)

    # Eventos de ratón, atajos de teclado y redimensionamiento
    cid_clic = fig.canvas.mpl_connect("button_press_event", al_hacer_clic)
    cid_mover = fig.canvas.mpl_connect("motion_notify_event", al_mover_raton)
    cid_soltar = fig.canvas.mpl_connect("button_release_event", al_soltar_raton)
    id_return = ventana.bind("<Return>", accion_extruir)
    id_undo_cmd = ventana.bind("<Command-z>", lambda _e: accion_deshacer())
    id_undo_ctrl = ventana.bind("<Control-z>", lambda _e: accion_deshacer())
    id_redo_cmd = ventana.bind("<Command-Shift-Z>", lambda _e: accion_rehacer())
    id_redo_cmd_l = ventana.bind("<Command-Shift-z>", lambda _e: accion_rehacer())
    id_redo_ctrl = ventana.bind("<Control-Shift-Z>", lambda _e: accion_rehacer())
    id_redo_ctrl_l = ventana.bind("<Control-Shift-z>", lambda _e: accion_rehacer())
    id_redo_y = ventana.bind("<Control-y>", lambda _e: accion_rehacer())
    id_redo_cmd_y = ventana.bind("<Command-y>", lambda _e: accion_rehacer())
    id_conf = widget_canvas.bind("<Configure>", lambda _e: actualizar_lienzo(), add="+")
    protocolo_anterior = ventana.protocol("WM_DELETE_WINDOW", al_cerrar)

    actualizar_lienzo()
    ventana.focus_force()
    ventana.wait_variable(finalizado)

    # Desconecta eventos y libera la figura al salir
    try:
        widget_canvas.unbind("<Configure>", id_conf)
    except Exception:
        pass
    for id_b in (
        id_return,
        id_undo_cmd,
        id_undo_ctrl,
        id_redo_cmd,
        id_redo_cmd_l,
        id_redo_ctrl,
        id_redo_ctrl_l,
        id_redo_y,
        id_redo_cmd_y,
    ):
        try:
            ventana.unbind(id_b)
        except Exception:
            pass

    for cid in (cid_clic, cid_mover, cid_soltar):
        try:
            fig.canvas.mpl_disconnect(cid)
        except Exception:
            pass

    try:
        fig.clear()
    except Exception:
        pass

    if es_propia:
        ventana.destroy()
    else:
        if protocolo_anterior:
            ventana.protocol("WM_DELETE_WINDOW", protocolo_anterior)
        marco_raiz.destroy()

    return resultado["vertices"], resultado["aristas"]


if __name__ == "__main__":
    verts, aris = ejecutar_paso_bezier()
    if verts is not None:
        print(f"Vértices 3D generados: {verts.shape}, Aristas: {aris.shape}")
