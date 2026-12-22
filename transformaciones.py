# Universidad: Instituto Tecnológico Superior de Progreso
# Carrera: Ingeniería en Sistemas Computacionales
# Asignatura: Graficación
# Alumno: Cauich Pat Pedro Antonio

"""
Módulo 2: motor de transformaciones 3D mediante matrices homogéneas de 4x4.
Aplica traslación (T), escalamiento (S) y rotación (Rx, Ry, Rz) con np.dot,
mantiene animación continua y permite control interactivo por teclado y captura.
"""

import sys
import tkinter as tk
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageDraw
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from matplotlib.collections import LineCollection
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
COLOR_MATRIZ_T = "#7E52BC"
COLOR_MATRIZ_W = "#2E7D32"
COLOR_MATRIZ_CERO = "#9CA3AF"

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


from bezier import crear_icono, _crear_icono


# ---------------------------------------------------------------------------
# Matrices 4x4 y transformaciones 3D
# ---------------------------------------------------------------------------

def matriz_traslacion(tx: float, ty: float, tz: float) -> np.ndarray:
    """Construye la matriz homogénea 4x4 de traslación T(tx, ty, tz)."""
    return np.array(
        [
            [1.0, 0.0, 0.0, float(tx)],
            [0.0, 1.0, 0.0, float(ty)],
            [0.0, 0.0, 1.0, float(tz)],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def matriz_escalamiento(sx: float, sy: float, sz: float) -> np.ndarray:
    """Construye la matriz homogénea 4x4 de escalamiento S(sx, sy, sz)."""
    return np.array(
        [
            [float(sx), 0.0, 0.0, 0.0],
            [0.0, float(sy), 0.0, 0.0],
            [0.0, 0.0, float(sz), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def matriz_rotacion_x(angulo_grados: float) -> np.ndarray:
    """Construye la matriz homogénea 4x4 de rotación Rx sobre el eje X."""
    rad = np.radians(angulo_grados)
    c = float(np.cos(rad))
    s = float(np.sin(rad))
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def matriz_rotacion_y(angulo_grados: float) -> np.ndarray:
    """Construye la matriz homogénea 4x4 de rotación Ry sobre el eje Y."""
    rad = np.radians(angulo_grados)
    c = float(np.cos(rad))
    s = float(np.sin(rad))
    return np.array(
        [
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def matriz_rotacion_z(angulo_grados: float) -> np.ndarray:
    """Construye la matriz homogénea 4x4 de rotación Rz sobre el eje Z."""
    rad = np.radians(angulo_grados)
    c = float(np.cos(rad))
    s = float(np.sin(rad))
    return np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def construir_matriz_modelo(
    tx: float,
    ty: float,
    tz: float,
    rx: float,
    ry: float,
    rz: float,
    escala: float,
) -> np.ndarray:
    """
    Arma la matriz 4x4 en orden T · Rz · Ry · Rx · S multiplicando la rotación 3x3
    por la escala uniforme y colocando la traslación en la última columna.
    """
    rad_x = np.radians(rx)
    cx, sx = float(np.cos(rad_x)), float(np.sin(rad_x))
    rad_y = np.radians(ry)
    cy, sy = float(np.cos(rad_y)), float(np.sin(rad_y))
    rad_z = np.radians(rz)
    cz, sz = float(np.cos(rad_z)), float(np.sin(rad_z))

    # Rotaciones 3x3 puras
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # R = Rz · Ry · Rx en 3x3 multiplicado por la escala uniforme
    rot_3x3 = np.dot(rot_z, np.dot(rot_y, rot_x)) * float(escala)

    # Coloca la parte 3x3 y la traslación en la matriz 4x4
    m4 = np.eye(4, dtype=np.float64)
    m4[:3, :3] = rot_3x3
    m4[0, 3] = float(tx)
    m4[1, 3] = float(ty)
    m4[2, 3] = float(tz)
    return m4


def aplicar_transformacion(matriz_4x4: np.ndarray, vertices_homogeneos: np.ndarray) -> np.ndarray:
    """Multiplica la matriz 4x4 por la matriz de vértices homogéneos (4, N)."""
    return np.dot(matriz_4x4, vertices_homogeneos)


def proyectar_escena_2d(
    vertices_mundo: np.ndarray,
    pitch_cam: float = 20.0,
    yaw_cam: float = -28.0,
) -> np.ndarray:
    """
    Proyecta vértices homogéneos 3D (4, N) al plano 2D del visor mediante
    matrices de vista 4x4 (rotación de cámara Rx * Ry) con np.dot.
    """
    vista = np.dot(matriz_rotacion_x(pitch_cam), matriz_rotacion_y(yaw_cam))
    en_camara = np.dot(vista, vertices_mundo)
    return en_camara[:2, :]


# ---------------------------------------------------------------------------
# Visor 3D interactivo y captura de fotograma
# ---------------------------------------------------------------------------

def ejecutar_paso_transformaciones(
    vertices_3d: np.ndarray,
    aristas: np.ndarray,
    ventana: ctk.CTk | None = None,
    estado_guardado: dict[str, object] | None = None,
) -> np.ndarray | str | None:
    """
    Muestra el visor 3D animado con controles de teclado y matriz 4x4 en vivo.
    Retorna la captura RGB (H, W, 3) en uint8 al presionar P, o None si se cierra.
    """
    es_windows = sys.platform.startswith("win")
    alto_min = 660 if es_windows else 720

    es_propia = ventana is None
    if es_propia:
        ctk.set_appearance_mode("light")
        ventana = ctk.CTk()
        ventana.title("Generador de logotipo 3D — Motor de transformaciones")
        ventana.geometry("1320x780")
        ventana.minsize(1120, alto_min)
        ventana.configure(fg_color=COLOR_FONDO)
    else:
        ventana.minsize(1120, alto_min)

    estado_base: dict[str, object] = {
        "tx": 0.0,
        "ty": 0.0,
        "tz": 0.0,
        "rx": 0.0,
        "ry": 0.0,
        "rz": 0.0,
        "auto_rx": False,
        "auto_ry": True,
        "auto_rz": False,
        "escala": 1.0,
        "cam_pitch": 20.0,
        "cam_yaw": -28.0,
        "cam_zoom": 1.0,
    }
    if estado_guardado:
        for k in estado_base:
            if k in estado_guardado:
                estado_base[k] = estado_guardado[k]

    estado = {
        **estado_base,
        "arrastre_x": 0,
        "arrastre_y": 0,
        "after_id": None,
        "cerrando": False,
    }
    captura_resultado: dict[str, object] = {"rgb": None, "accion": None}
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
    tarjeta_unificada.pack(fill="both", expand=True, padx=16, pady=10 if es_windows else 12)
    tarjeta_unificada.grid_rowconfigure(0, weight=0)
    tarjeta_unificada.grid_rowconfigure(1, weight=1)
    tarjeta_unificada.grid_rowconfigure(2, weight=0)
    tarjeta_unificada.grid_columnconfigure(0, weight=0, minsize=374)
    tarjeta_unificada.grid_columnconfigure(1, weight=1)

    # Cabecera superior
    cabecera_tarjeta = ctk.CTkFrame(tarjeta_unificada, fg_color="transparent", height=48)
    cabecera_tarjeta.grid(
        row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(6, 2) if es_windows else (10, 4)
    )
    cabecera_tarjeta.grid_propagate(False)

    lado_izq = ctk.CTkFrame(cabecera_tarjeta, fg_color="transparent")
    lado_izq.pack(side="left", fill="y")

    if not es_propia:
        ico_volver = _crear_icono("volver", COLOR_TEXTO, 16)
        btn_volver = ctk.CTkButton(
            lado_izq,
            text=" Volver",
            image=ico_volver,
            compound="left",
            anchor="center",
            width=98,
            height=38,
            corner_radius=19,
            fg_color=COLOR_BOTON,
            hover_color=COLOR_BOTON_HOVER,
            text_color=COLOR_TEXTO,
            font=(FUENTE_SANS, 12, "bold"),
            command=lambda: accion_volver(),
        )
        btn_volver.pack(side="left", padx=(0, 12), pady=6)

    ctk.CTkLabel(
        lado_izq,
        text="Paso 2: Motor 3D",
        font=(FUENTE_SANS, 15, "bold"),
        text_color=COLOR_TEXTO,
    ).pack(side="left", pady=8)

    lado_der = ctk.CTkFrame(cabecera_tarjeta, fg_color="transparent")
    lado_der.pack(side="right", fill="y")

    ico_reiniciar = _crear_icono("reiniciar", COLOR_TEXTO, 17)
    ico_capturar = _crear_icono("capturar", "#FFFFFF")

    # Panel izquierdo de controles
    tarjeta_controles = ctk.CTkFrame(
        tarjeta_unificada,
        fg_color="transparent",
        width=374,
    )
    tarjeta_controles.grid(row=1, column=0, sticky="nsew", padx=(14, 8), pady=0)
    tarjeta_controles.grid_propagate(False)

    # Contenedor derecho del visor 3D
    tarjeta_visor = ctk.CTkFrame(
        tarjeta_unificada,
        fg_color="transparent",
    )
    tarjeta_visor.grid(row=1, column=1, sticky="nsew", padx=(0, 14), pady=0)

    # Pie con instrucciones de uso
    pady_pie = (2, 6) if es_windows else (4, 10)
    lbl_ayuda_teclado = ctk.CTkLabel(
        tarjeta_unificada,
        text="Debajo de cada botón se indica su tecla correspondiente",
        font=(FUENTE_SANS, 11),
        text_color=COLOR_TEXTO_SUAVE,
        anchor="center",
    )
    lbl_ayuda_teclado.grid(row=2, column=0, sticky="ew", padx=(16, 12), pady=pady_pie)

    lbl_sugerencia_camara = ctk.CTkLabel(
        tarjeta_unificada,
        text="Arrastra para rotar la vista o usa la rueda del mouse para hacer zoom",
        font=(FUENTE_SANS, 11),
        text_color=COLOR_TEXTO_SUAVE,
        anchor="center",
    )
    lbl_sugerencia_camara.grid(row=2, column=1, sticky="ew", padx=(0, 14), pady=pady_pie)

    # Lienzo Matplotlib del visor 3D
    fig = Figure(figsize=(7.0, 5.4), dpi=100, facecolor=COLOR_TARJETA)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor("#FFFFFF")
    ax.set_xticks([])
    ax.set_yticks([])
    for espina in ax.spines.values():
        espina.set_visible(False)

    canvas_mpl = FigureCanvasTkAgg(fig, master=tarjeta_visor)
    widget_canvas = canvas_mpl.get_tk_widget()
    widget_canvas.pack(fill="both", expand=True, padx=6, pady=(6, 2))

    # Vértices fijos de la rejilla y los ejes en coordenadas homogéneas
    coords_rejilla = np.linspace(-8.5, 8.5, 18)
    lineas_x = np.array(
        [[[-8.5, 0.0, z, 1.0], [8.5, 0.0, z, 1.0]] for z in coords_rejilla],
        dtype=np.float64,
    )
    lineas_z = np.array(
        [[[x, 0.0, -8.5, 1.0], [x, 0.0, 8.5, 1.0]] for x in coords_rejilla],
        dtype=np.float64,
    )
    rejilla_4d = np.vstack((lineas_x, lineas_z)).reshape(-1, 4).T  # (4, 72)

    ejes_4d = np.array(
        [
            # +X: 0..1,    +Y: 2..3,    +Z: 4..5,    -X: 6..7,    -Y: 8..9,    -Z: 10..11
            [0.0, 7.5, 0.0, 0.0, 0.0, 0.0, 0.0, -7.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 7.5, 0.0, 0.0, 0.0, 0.0, 0.0, -7.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 7.5, 0.0, 0.0, 0.0, 0.0, 0.0, -7.5],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )

    col_rejilla = LineCollection([], colors="#E5E7EB", linewidths=0.75, zorder=1, clip_on=False)
    ax.add_collection(col_rejilla)

    # Ejes positivos principales (sólidos)
    (linea_eje_pos_x,) = ax.plot([], [], color="#E53935", linewidth=1.8, zorder=2, clip_on=False)
    (linea_eje_pos_y,) = ax.plot([], [], color="#43A047", linewidth=1.8, zorder=2, clip_on=False)
    (linea_eje_pos_z,) = ax.plot([], [], color="#1E88E5", linewidth=1.8, zorder=2, clip_on=False)
    txt_eje_pos_x = ax.text(0.0, 0.0, "+X", color="#E53935", fontsize=9, fontweight="bold", clip_on=False)
    txt_eje_pos_y = ax.text(0.0, 0.0, "+Y", color="#43A047", fontsize=9, fontweight="bold", clip_on=False)
    txt_eje_pos_z = ax.text(0.0, 0.0, "+Z", color="#1E88E5", fontsize=9, fontweight="bold", clip_on=False)

    # Ejes negativos complementarios (punteados discretos)
    (linea_eje_neg_x,) = ax.plot([], [], color="#EF9A9A", linewidth=1.1, linestyle="--", zorder=2, clip_on=False)
    (linea_eje_neg_y,) = ax.plot([], [], color="#A5D6A7", linewidth=1.1, linestyle="--", zorder=2, clip_on=False)
    (linea_eje_neg_z,) = ax.plot([], [], color="#90CAF9", linewidth=1.1, linestyle="--", zorder=2, clip_on=False)
    txt_eje_neg_x = ax.text(0.0, 0.0, "-X", color="#EF9A9A", fontsize=8, clip_on=False)
    txt_eje_neg_y = ax.text(0.0, 0.0, "-Y", color="#A5D6A7", fontsize=8, clip_on=False)
    txt_eje_neg_z = ax.text(0.0, 0.0, "-Z", color="#90CAF9", fontsize=8, clip_on=False)

    # Separar aristas si el modelo viene extruido con 3N aristas
    n_verts = vertices_3d.shape[1]
    n_contorno = n_verts // 2
    es_extruido_estandar = (n_verts % 2 == 0) and (len(aristas) == 3 * n_contorno)

    if es_extruido_estandar:
        aristas_fondo = aristas[:n_contorno]
        aristas_frente = aristas[n_contorno : 2 * n_contorno]
        aristas_lados = aristas[2 * n_contorno :]
        col_fondo = LineCollection([], colors="#4A148C", linewidths=1.9, zorder=3, clip_on=False)
        col_lados = LineCollection([], colors="#9575CD", linewidths=1.3, alpha=0.85, zorder=4, clip_on=False)
        col_frente = LineCollection([], colors="#7B1FA2", linewidths=2.6, zorder=5, clip_on=False)
        ax.add_collection(col_fondo)
        ax.add_collection(col_lados)
        ax.add_collection(col_frente)
    else:
        col_malla = LineCollection([], colors="#7B1FA2", linewidths=2.2, zorder=4, clip_on=False)
        ax.add_collection(col_malla)

    # Panel izquierdo: controles de escalamiento, rotación y traslación con teclas
    temporizadores_brillo: dict[object, str] = {}

    def _normalizar_angulo(angulo: float) -> float:
        valor = ((float(angulo) + 180.0) % 360.0) - 180.0
        return 180.0 if (valor == -180.0 and angulo > 0) else valor

    def iluminar_control(
        boton: ctk.CTkButton,
        insignia: ctk.CTkLabel | None = None,
        fg_normal: str = "#F8FAFC",
        text_normal: str = COLOR_TEXTO,
        border_normal: str | None = COLOR_BORDE,
        hover_normal: str = COLOR_ACENTO_SUAVE,
    ):
        """Ilumina brevemente el botón y su insignia de tecla al pulsarse (tecla o ratón)."""
        id_prev = temporizadores_brillo.get(boton)
        if id_prev is not None:
            try:
                ventana.after_cancel(id_prev)
            except Exception:
                pass

        conf_activo: dict[str, object] = {
            "fg_color": COLOR_ACENTO,
            "hover_color": COLOR_ACENTO,
            "text_color": "#FFFFFF",
        }
        if border_normal is not None:
            conf_activo["border_color"] = COLOR_ACENTO
        boton.configure(**conf_activo)

        if insignia is not None:
            insignia.configure(text_color=COLOR_ACENTO_HOVER)

        def restaurar():
            temporizadores_brillo.pop(boton, None)
            if estado["cerrando"]:
                return
            try:
                if not boton.winfo_exists():
                    return
                conf_norm: dict[str, object] = {
                    "fg_color": fg_normal,
                    "hover_color": hover_normal,
                    "text_color": text_normal,
                }
                if border_normal is not None:
                    conf_norm["border_color"] = border_normal
                boton.configure(**conf_norm)
                if insignia is not None and insignia.winfo_exists():
                    insignia.configure(text_color=COLOR_TEXTO_SUAVE)
            except Exception:
                pass

        temporizadores_brillo[boton] = ventana.after(170, restaurar)

    # En Windows las fuentes y el escalado DPI consumen más altura vertical;
    # se compactan ligeramente los controles solo ahí para mantener macOS intacto.
    tam_titulo_sec = 13 if es_windows else 14
    pady_titulo_sec = (0, 2) if es_windows else (0, 6)
    pady_sec_escala = (0, 4) if es_windows else (0, 10)
    pady_sec_rot = (0, 4) if es_windows else (0, 10)
    pady_sec_tras = (0, 2) if es_windows else (0, 6)
    alto_btn_ctrl = 26 if es_windows else 30
    radio_btn_ctrl = alto_btn_ctrl // 2
    ancho_btn_paso = 42 if es_windows else 44
    col_min_paso = 48 if es_windows else 50
    col_min_val = 40 if es_windows else 42
    tam_fuente_paso = 13 if es_windows else 14
    tam_fuente_eje = 12 if es_windows else 13
    tam_fuente_val = 11 if es_windows else 12
    tam_badge_esc = 12 if es_windows else 14
    pady_badge_esc = (1, 0) if es_windows else (4, 0)
    tam_badge_ctrl = 11 if es_windows else 13
    pady_badge_ctrl = (1, 0) if es_windows else (3, 0)
    alto_slider_wrap = 24 if es_windows else 28
    alto_tick = 14 if es_windows else 16
    alto_slider = 12 if es_windows else 14
    pady_slider = 4 if es_windows else 6
    pady_bloque = 1 if es_windows else 2
    ancho_btn_auto = 48 if es_windows else 52
    alto_btn_auto = 22 if es_windows else 28
    tam_fuente_auto = 10 if es_windows else 12

    interior_controles = ctk.CTkFrame(tarjeta_controles, fg_color="transparent")
    interior_controles.pack(expand=True, fill="x", padx=12, pady=2 if es_windows else 6)

    # --- Bloque de escalamiento ---
    sec_escala = ctk.CTkFrame(interior_controles, fg_color="transparent")
    sec_escala.pack(fill="x", pady=pady_sec_escala)

    ctk.CTkLabel(
        sec_escala,
        text="Escalamiento",
        font=(FUENTE_SANS, tam_titulo_sec, "bold"),
        text_color=COLOR_TEXTO,
    ).pack(anchor="center", pady=pady_titulo_sec)

    fila_escala = ctk.CTkFrame(sec_escala, fg_color="transparent")
    fila_escala.pack(fill="x")
    fila_escala.grid_columnconfigure((0, 1, 2), weight=1)

    def aplicar_factor_escala(factor: float):
        estado["escala"] = float(factor)
        actualizar_escena()

    def click_escala(val_e: float, b_widget: ctk.CTkButton, bdg_widget: ctk.CTkLabel):
        aplicar_factor_escala(val_e)
        iluminar_control(b_widget, bdg_widget, COLOR_ACENTO_SUAVE, COLOR_ACENTO_HOVER, None, COLOR_ACENTO_SUAVE)

    botones_escala: dict[float, ctk.CTkButton] = {}
    badges_escala: dict[float, ctk.CTkLabel] = {}
    for idx_e, (etiqueta_e, valor_e, tecla_e) in enumerate(
        [("0.5×", 0.5, "−"), ("1.0×", 1.0, "1"), ("2.0×", 2.0, "+")]
    ):
        btn_e = ctk.CTkButton(
            fila_escala,
            text=etiqueta_e,
            anchor="center",
            height=alto_btn_ctrl,
            corner_radius=radio_btn_ctrl,
            fg_color=COLOR_BOTON,
            hover_color=COLOR_BOTON_HOVER,
            text_color=COLOR_TEXTO,
            border_width=1,
            border_color=COLOR_BORDE,
            font=(FUENTE_SANS, 12, "bold"),
            command=lambda v=valor_e: click_escala(v, botones_escala[v], badges_escala[v]),
        )
        btn_e.grid(row=0, column=idx_e, padx=5, sticky="ew")
        botones_escala[valor_e] = btn_e

        badge_e = ctk.CTkLabel(
            fila_escala,
            text=tecla_e,
            font=(FUENTE_MONO, tam_badge_esc, "bold"),
            text_color=COLOR_TEXTO_SUAVE,
        )
        badge_e.grid(row=1, column=idx_e, pady=pady_badge_esc)
        badges_escala[valor_e] = badge_e

    badge_esc_05 = badges_escala[0.5]
    badge_esc_10 = badges_escala[1.0]
    badge_esc_20 = badges_escala[2.0]

    def crear_fila_slider(
        parent: ctk.CTkFrame,
        eje: str,
        color_eje: str,
        min_val: float,
        max_val: float,
        paso: float,
        init_val: float,
        es_grado: bool,
        tecla_menos: str,
        tecla_mas: str,
        on_change,
        on_step,
        on_auto_toggle=None,
    ) -> dict[str, object]:
        """Crea una fila de control con botones de paso, slider y atajos."""
        bloque = ctk.CTkFrame(parent, fg_color="transparent")
        bloque.pack(fill="x", pady=pady_bloque)
        bloque.grid_columnconfigure(0, weight=0, minsize=20)
        bloque.grid_columnconfigure(1, weight=0, minsize=col_min_paso)
        bloque.grid_columnconfigure(2, weight=1)
        bloque.grid_columnconfigure(3, weight=0, minsize=col_min_paso)
        bloque.grid_columnconfigure(4, weight=0, minsize=col_min_val)

        ctk.CTkLabel(
            bloque,
            text=eje,
            font=(FUENTE_MONO, tam_fuente_eje, "bold"),
            text_color=color_eje,
        ).grid(row=0, column=0, padx=(0, 4))

        def click_menos():
            iluminar_control(btn_menos, badge_menos)
            on_step(-1)

        btn_menos = ctk.CTkButton(
            bloque,
            text="−",
            font=(FUENTE_SANS, tam_fuente_paso, "bold"),
            width=ancho_btn_paso,
            height=alto_btn_ctrl,
            corner_radius=radio_btn_ctrl,
            fg_color="#F8FAFC",
            text_color=COLOR_TEXTO,
            hover_color=COLOR_ACENTO_SUAVE,
            border_width=1,
            border_color=COLOR_BORDE,
            command=click_menos,
        )
        btn_menos.grid(row=0, column=1)

        slider_wrap = ctk.CTkFrame(bloque, fg_color="transparent", height=alto_slider_wrap)
        slider_wrap.grid(row=0, column=2, sticky="ew", padx=6)

        tick = ctk.CTkFrame(slider_wrap, fg_color="#CBD5E1", width=2, height=alto_tick, corner_radius=1)
        tick.place(relx=0.5, rely=0.5, anchor="center")

        n_pasos = max(1, int(round((max_val - min_val) / paso)))
        slider = ctk.CTkSlider(
            slider_wrap,
            from_=min_val,
            to=max_val,
            number_of_steps=n_pasos,
            fg_color="#EDF2F7",
            progress_color="#EDF2F7",
            button_color=COLOR_ACENTO,
            button_hover_color=COLOR_ACENTO_HOVER,
            height=alto_slider,
            command=on_change,
        )
        slider.set(init_val)
        slider.pack(fill="x", expand=True, pady=pady_slider)
        # Colocar el tick detrás del slider y reenviar eventos de ratón si se toca directamente
        tick.lower()

        def _fwd_tick_evento(evt, nom_evento: str):
            try:
                sx = evt.x_root - slider._canvas.winfo_rootx()
                sy = evt.y_root - slider._canvas.winfo_rooty()
                slider._canvas.event_generate(nom_evento, x=sx, y=sy)
            except Exception:
                pass

        tick.bind("<Button-1>", lambda e: _fwd_tick_evento(e, "<Button-1>"))
        tick.bind("<B1-Motion>", lambda e: _fwd_tick_evento(e, "<B1-Motion>"))
        tick.bind("<ButtonRelease-1>", lambda e: _fwd_tick_evento(e, "<ButtonRelease-1>"))

        def click_mas():
            iluminar_control(btn_mas, badge_mas)
            on_step(1)

        btn_mas = ctk.CTkButton(
            bloque,
            text="+",
            font=(FUENTE_SANS, tam_fuente_paso, "bold"),
            width=ancho_btn_paso,
            height=alto_btn_ctrl,
            corner_radius=radio_btn_ctrl,
            fg_color="#F8FAFC",
            text_color=COLOR_TEXTO,
            hover_color=COLOR_ACENTO_SUAVE,
            border_width=1,
            border_color=COLOR_BORDE,
            command=click_mas,
        )
        btn_mas.grid(row=0, column=3)

        txt_init = f"{int(round(init_val))}°" if es_grado else f"{init_val:.1f}"
        lbl_val = ctk.CTkLabel(
            bloque,
            text=txt_init,
            font=(FUENTE_MONO, tam_fuente_val, "bold"),
            text_color=COLOR_TEXTO,
            anchor="e",
        )
        lbl_val.grid(row=0, column=4, sticky="e", padx=(4, 0))

        # Etiquetas de atajo centradas bajo los botones de paso
        badge_menos = ctk.CTkLabel(
            bloque,
            text=tecla_menos,
            font=(FUENTE_MONO, tam_badge_ctrl, "bold"),
            text_color=COLOR_TEXTO_SUAVE,
        )
        badge_menos.grid(row=1, column=1, pady=pady_badge_ctrl)

        # Botón para activar o pausar el giro automático
        btn_auto = None
        if on_auto_toggle is not None:
            btn_auto = ctk.CTkButton(
                bloque,
                text="▷",
                width=ancho_btn_auto,
                height=alto_btn_auto,
                corner_radius=alto_btn_auto // 2,
                font=(FUENTE_SANS, tam_fuente_auto, "bold"),
                fg_color="#F8FAFC",
                text_color=COLOR_TEXTO_SUAVE,
                hover_color=COLOR_ACENTO_SUAVE,
                border_width=1,
                border_color=COLOR_BORDE,
                command=on_auto_toggle,
            )
            btn_auto.grid(row=1, column=2, pady=pady_badge_ctrl)

        badge_mas = ctk.CTkLabel(
            bloque,
            text=tecla_mas,
            font=(FUENTE_MONO, tam_badge_ctrl, "bold"),
            text_color=COLOR_TEXTO_SUAVE,
        )
        badge_mas.grid(row=1, column=3, pady=pady_badge_ctrl)

        return {
            "slider": slider,
            "lbl_val": lbl_val,
            "btn_menos": btn_menos,
            "btn_mas": btn_mas,
            "badge_menos": badge_menos,
            "badge_mas": badge_mas,
            "btn_auto": btn_auto,
        }

    # --- Bloque de rotación ---
    sec_rot = ctk.CTkFrame(interior_controles, fg_color="transparent")
    sec_rot.pack(fill="x", pady=pady_sec_rot)

    ctk.CTkLabel(
        sec_rot,
        text="Rotación",
        font=(FUENTE_SANS, tam_titulo_sec, "bold"),
        text_color=COLOR_TEXTO,
    ).pack(anchor="center", pady=pady_titulo_sec)

    def toggle_auto_eje(clave_auto: str):
        estado[clave_auto] = not estado.get(clave_auto, False)
        sincronizar_botones_auto()

    def sincronizar_botones_auto():
        """Actualiza el color e ícono de reproducción/pausa de cada eje."""
        mapeo_auto = [
            ("rx", "auto_rx", "#E53935"),
            ("ry", "auto_ry", "#43A047"),
            ("rz", "auto_rz", "#1E88E5"),
        ]
        for clave_rot, clave_auto, col_act in mapeo_auto:
            ctrl = controles_rot.get(clave_rot)
            if not ctrl or not ctrl.get("btn_auto"):
                continue
            esta_activo = bool(estado.get(clave_auto, False))
            btn_a = ctrl["btn_auto"]
            if esta_activo:
                btn_a.configure(
                    text="II",
                    fg_color=col_act,
                    text_color="#FFFFFF",
                    hover_color=col_act,
                    border_width=0,
                )
            else:
                btn_a.configure(
                    text="▷",
                    fg_color="#F8FAFC",
                    text_color=COLOR_TEXTO_SUAVE,
                    hover_color=COLOR_ACENTO_SUAVE,
                    border_width=1,
                    border_color=COLOR_BORDE,
                )

    def al_mover_rot(clave: str, valor: float):
        estado[clave] = _normalizar_angulo(valor)
        actualizar_escena()

    def al_paso_rot(clave: str, signo: int):
        estado[clave] = _normalizar_angulo(estado[clave] + signo * 10.0)
        actualizar_escena()

    CONFIG_ROT = [
        ("rx", "X", "#E53935", "Shift+X", "X", "auto_rx"),
        ("ry", "Y", "#43A047", "Shift+Y", "Y", "auto_ry"),
        ("rz", "Z", "#1E88E5", "Shift+Z", "Z", "auto_rz"),
    ]
    controles_rot = {
        k: crear_fila_slider(
            sec_rot, eje, col, -180.0, 180.0, 1.0, float(estado[k]), True,
            t_menos, t_mas,
            lambda v, clave=k: al_mover_rot(clave, v),
            lambda d, clave=k: al_paso_rot(clave, d),
            lambda auto_k=k_auto: toggle_auto_eje(auto_k),
        )
        for k, eje, col, t_menos, t_mas, k_auto in CONFIG_ROT
    }

    # --- Bloque de traslación ---
    sec_tras = ctk.CTkFrame(interior_controles, fg_color="transparent")
    sec_tras.pack(fill="x", pady=pady_sec_tras)

    ctk.CTkLabel(
        sec_tras,
        text="Traslación",
        font=(FUENTE_SANS, tam_titulo_sec, "bold"),
        text_color=COLOR_TEXTO,
    ).pack(anchor="center", pady=pady_titulo_sec)

    def al_mover_tras(clave: str, valor: float):
        estado[clave] = float(np.clip(valor, -3.6, 3.6))
        actualizar_escena()

    def al_paso_tras(clave: str, signo: int):
        estado[clave] = float(np.clip(estado[clave] + signo * 0.3, -3.6, 3.6))
        actualizar_escena()

    CONFIG_TRAS = [
        ("tx", "X", "#E53935", "←", "→"),
        ("ty", "Y", "#43A047", "↓", "↑"),
        ("tz", "Z", "#1E88E5", "Q", "E"),
    ]
    controles_tras = {
        k: crear_fila_slider(
            sec_tras, eje, col, -3.6, 3.6, 0.3, float(estado[k]), False,
            t_menos, t_mas,
            lambda v, clave=k: al_mover_tras(clave, v),
            lambda d, clave=k: al_paso_tras(clave, d),
        )
        for k, eje, col, t_menos, t_mas in CONFIG_TRAS
    }

    # Tarjeta flotante de la matriz 4x4 sobre el lienzo
    hud_card = FancyBboxPatch(
        (0.68, 0.70), 0.28, 0.26,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor="#FFFFFF",
        edgecolor=COLOR_BORDE,
        linewidth=1.2,
        alpha=0.98,
        transform=ax.transAxes,
        zorder=50,
        visible=False,
    )
    ax.add_patch(hud_card)

    # Encabezados y celdas de texto de la matriz 4x4
    hud_encabezados_col: list = []
    hud_valores: dict[tuple[int, int], object] = {}

    for c_idx, tit_c in enumerate(["X", "Y", "Z", "T"]):
        c_color = COLOR_MATRIZ_T if tit_c == "T" else COLOR_TEXTO_SUAVE
        txt = ax.text(
            0.0, 0.0, tit_c,
            transform=ax.transAxes,
            ha="center", va="center",
            fontfamily="monospace",
            fontsize=9.5,
            fontweight="bold",
            color=c_color,
            zorder=51,
            visible=False,
        )
        hud_encabezados_col.append(txt)

    for r_idx in range(4):
        for c_idx in range(4):
            val_txt = ax.text(
                0.0, 0.0, "0.00",
                transform=ax.transAxes,
                ha="center", va="center",
                fontfamily="monospace",
                fontsize=9.5,
                color=COLOR_TEXTO,
                zorder=51,
                visible=False,
            )
            hud_valores[(r_idx, c_idx)] = val_txt

    matriz_inicia_vis = bool(estado_guardado.get("matriz_visible", False)) if estado_guardado else False
    estado_matriz = {"visible": matriz_inicia_vis}

    def toggle_matriz():
        """Muestra u oculta la tarjeta de la matriz 4x4."""
        estado_matriz["visible"] = not estado_matriz["visible"]
        vis = estado_matriz["visible"]
        hud_card.set_visible(vis)
        for t in hud_encabezados_col:
            t.set_visible(vis)
        for t in hud_valores.values():
            t.set_visible(vis)

        if vis:
            btn_toggle_matriz.configure(
                fg_color=COLOR_ACENTO_SUAVE,
                text_color=COLOR_ACENTO_HOVER,
            )
            reposicionar_hud()
            actualizar_escena()
        else:
            btn_toggle_matriz.configure(
                fg_color=COLOR_BOTON,
                text_color=COLOR_TEXTO,
            )
            canvas_mpl.draw_idle()

    btn_toggle_matriz = ctk.CTkButton(
        lado_der,
        text="Ver matriz",
        font=(FUENTE_SANS, 12, "bold"),
        width=105,
        height=38,
        corner_radius=19,
        fg_color=COLOR_ACENTO_SUAVE if matriz_inicia_vis else COLOR_BOTON,
        hover_color=COLOR_BOTON_HOVER,
        text_color=COLOR_ACENTO_HOVER if matriz_inicia_vis else COLOR_TEXTO,
        command=toggle_matriz,
    )

    if matriz_inicia_vis:
        hud_card.set_visible(True)
        for t in hud_encabezados_col:
            t.set_visible(True)
        for t in hud_valores.values():
            t.set_visible(True)

    def actualizar_ejes_y_rejilla():
        """Proyecta y redibuja los ejes coordenados y la rejilla del visor."""
        pitch = estado["cam_pitch"]
        yaw = estado["cam_yaw"]

        rej_2d = proyectar_escena_2d(rejilla_4d, pitch, yaw).T.reshape(-1, 2, 2)
        col_rejilla.set_segments(rej_2d)

        ejes_2d = proyectar_escena_2d(ejes_4d, pitch, yaw)

        # Ejes positivos principales
        linea_eje_pos_x.set_data([ejes_2d[0, 0], ejes_2d[0, 1]], [ejes_2d[1, 0], ejes_2d[1, 1]])
        linea_eje_pos_y.set_data([ejes_2d[0, 2], ejes_2d[0, 3]], [ejes_2d[1, 2], ejes_2d[1, 3]])
        linea_eje_pos_z.set_data([ejes_2d[0, 4], ejes_2d[0, 5]], [ejes_2d[1, 4], ejes_2d[1, 5]])

        txt_eje_pos_x.set_position((ejes_2d[0, 1] + 0.15, ejes_2d[1, 1]))
        txt_eje_pos_y.set_position((ejes_2d[0, 3] + 0.15, ejes_2d[1, 3]))
        txt_eje_pos_z.set_position((ejes_2d[0, 5], ejes_2d[1, 5] + 0.15))

        # Ejes negativos complementarios
        linea_eje_neg_x.set_data([ejes_2d[0, 6], ejes_2d[0, 7]], [ejes_2d[1, 6], ejes_2d[1, 7]])
        linea_eje_neg_y.set_data([ejes_2d[0, 8], ejes_2d[0, 9]], [ejes_2d[1, 8], ejes_2d[1, 9]])
        linea_eje_neg_z.set_data([ejes_2d[0, 10], ejes_2d[0, 11]], [ejes_2d[1, 10], ejes_2d[1, 11]])

        txt_eje_neg_x.set_position((ejes_2d[0, 7] - 0.20, ejes_2d[1, 7]))
        txt_eje_neg_y.set_position((ejes_2d[0, 9] - 0.20, ejes_2d[1, 9]))
        txt_eje_neg_z.set_position((ejes_2d[0, 11], ejes_2d[1, 11] - 0.20))

    _cache_controles: dict[str, object] = {}

    def sincronizar_controles():
        """Actualiza sliders y botones de escala solo si cambió su valor."""
        for clave_r, ctrl in controles_rot.items():
            val_r = _normalizar_angulo(estado[clave_r])
            if val_r != _cache_controles.get(clave_r):
                _cache_controles[clave_r] = val_r
                ctrl["slider"].set(val_r)
                ctrl["lbl_val"].configure(text=f"{int(round(val_r))}°")

        for clave_t, ctrl in controles_tras.items():
            val_t = round(float(np.clip(estado[clave_t], -3.6, 3.6)), 2)
            if val_t != _cache_controles.get(clave_t):
                _cache_controles[clave_t] = val_t
                ctrl["slider"].set(val_t)
                ctrl["lbl_val"].configure(text=f"{val_t:.1f}")

        # Resaltar la pastilla de escala activa (0.5×, 1.0× o 2.0×) únicamente si cambió
        escala_act = float(estado["escala"])
        if escala_act != _cache_controles.get("escala"):
            _cache_controles["escala"] = escala_act
            for factor_e, btn_e in botones_escala.items():
                if abs(factor_e - escala_act) < 1e-4:
                    btn_e.configure(fg_color=COLOR_ACENTO_SUAVE, text_color=COLOR_ACENTO_HOVER)
                else:
                    btn_e.configure(fg_color=COLOR_BOTON, text_color=COLOR_TEXTO)

    def reposicionar_hud():
        """Calcula la posición de la tarjeta de matriz respecto al botón 'Ver matriz'."""
        if not hud_card.get_visible():
            return
        ancho_px = widget_canvas.winfo_width()
        alto_px = widget_canvas.winfo_height()
        pad_x, pad_y = 16.0, 14.0
        w_col, h_row = 44.0, 26.0

        card_w_px = pad_x + (4.0 * w_col) + pad_x  # 208.0 px exactos
        card_h_px = pad_y + (5.0 * h_row) + pad_y  # 158.0 px exactos

        if ancho_px > 50 and alto_px > 50:
            try:
                rx_btn = btn_toggle_matriz.winfo_rootx()
                w_btn = btn_toggle_matriz.winfo_width()
                rx_can = widget_canvas.winfo_rootx()
                if rx_btn > 0 and rx_can > 0 and w_btn > 10:
                    cx_en_canvas = (rx_btn + w_btn / 2.0) - rx_can
                    left_px = cx_en_canvas - (card_w_px / 2.0)
                else:
                    left_px = ancho_px - 180.0 - card_w_px
            except Exception:
                left_px = ancho_px - 180.0 - card_w_px

            left_px = max(10.0, min(ancho_px - card_w_px - 10.0, left_px))
            top_offset = 12.0

            x0_norm = left_px / ancho_px
            y0_norm = max(0.0, 1.0 - (top_offset + card_h_px) / alto_px)
            pw_norm = card_w_px / ancho_px
            ph_norm = card_h_px / alto_px
            r_size = 14.0 / alto_px

            col_centers_rel = [pad_x + w_col * (j + 0.5) for j in range(4)]
            row_centers_rel = [pad_y + h_row * (i + 0.5) + 1.0 for i in range(5)]

            col_xs_norm = [(left_px + cx) / ancho_px for cx in col_centers_rel]
            row_ys_norm = [1.0 - (top_offset + ry) / alto_px for ry in row_centers_rel]
        else:
            x0_norm, y0_norm, pw_norm, ph_norm, r_size = 0.68, 0.70, 0.28, 0.26, 0.02
            col_xs_norm = [x0_norm + pw_norm * (0.15 + 0.23 * j) for j in range(4)]
            row_ys_norm = [y0_norm + ph_norm * (0.85 - 0.18 * i) for i in range(5)]

        hud_card.set_x(x0_norm)
        hud_card.set_y(y0_norm)
        hud_card.set_width(pw_norm)
        hud_card.set_height(ph_norm)
        hud_card.set_boxstyle(f"round,pad=0.0,rounding_size={r_size:.4f}")

        for c_idx, txt in enumerate(hud_encabezados_col):
            txt.set_position((col_xs_norm[c_idx], row_ys_norm[0]))

        for r in range(4):
            for c in range(4):
                hud_valores[(r, c)].set_position((col_xs_norm[c], row_ys_norm[r + 1]))

    def actualizar_limites_camara():
        """Ajusta los límites del visor 2D y reposiciona el HUD en eventos de zoom o redimensionamiento."""
        ancho_px = widget_canvas.winfo_width()
        alto_px = widget_canvas.winfo_height()
        aspecto = (ancho_px / alto_px) if (ancho_px > 10 and alto_px > 10) else 1.35
        zoom_actual = estado["cam_zoom"]

        if (aspecto, zoom_actual) != estado.get("_vista_cache"):
            estado["_vista_cache"] = (aspecto, zoom_actual)
            limite_y = 11.4 / zoom_actual
            limite_x = limite_y * aspecto
            ax.set_xlim(-limite_x, limite_x)
            ax.set_ylim(-limite_y, limite_y)
            ax.set_aspect("equal")

        reposicionar_hud()

    def actualizar_escena():
        """Recalcula la matriz modelo, proyecta el objeto 3D y refresca el visor."""
        if estado["cerrando"]:
            return

        # Construye la matriz modelo, transforma los vértices 3D y proyecta a 2D
        matriz_m = construir_matriz_modelo(
            estado["tx"],
            estado["ty"],
            estado["tz"],
            estado["rx"],
            estado["ry"],
            estado["rz"],
            estado["escala"],
        )
        verts_mundo = aplicar_transformacion(matriz_m, vertices_3d)
        pts_2d = proyectar_escena_2d(verts_mundo, estado["cam_pitch"], estado["cam_yaw"]).T

        if es_extruido_estandar:
            col_fondo.set_segments(pts_2d[aristas_fondo])
            col_lados.set_segments(pts_2d[aristas_lados])
            col_frente.set_segments(pts_2d[aristas_frente])
        else:
            col_malla.set_segments(pts_2d[aristas])

        # Actualizar valores numéricos del HUD solo si está visible
        if hud_card.get_visible():
            for r in range(4):
                for c in range(4):
                    lbl = hud_valores[(r, c)]
                    lbl.set_text(f"{matriz_m[r, c]:.2f}")
                    if c == 3 and r < 3:
                        lbl.set_color(COLOR_MATRIZ_T)
                        lbl.set_weight("bold")
                    elif r == 3 and c == 3:
                        lbl.set_color(COLOR_MATRIZ_W)
                        lbl.set_weight("bold")
                    elif r == 3:
                        lbl.set_color(COLOR_MATRIZ_CERO)
                        lbl.set_weight("normal")
                    else:
                        lbl.set_color(COLOR_TEXTO)
                        lbl.set_weight("normal")

        sincronizar_controles()
        canvas_mpl.draw_idle()

    def bucle_animacion():
        """Avanza el giro automático de los ejes activos cada 33 ms."""
        if estado["cerrando"]:
            return
        hubo_cambio = False
        if estado.get("auto_rx", False):
            estado["rx"] = _normalizar_angulo(estado["rx"] + 1.5)
            hubo_cambio = True
        if estado.get("auto_ry", False):
            estado["ry"] = _normalizar_angulo(estado["ry"] + 1.8)
            hubo_cambio = True
        if estado.get("auto_rz", False):
            estado["rz"] = _normalizar_angulo(estado["rz"] + 1.2)
            hubo_cambio = True
        if hubo_cambio:
            actualizar_escena()
        estado["after_id"] = ventana.after(33, bucle_animacion)

    def _cancelar_temporizadores():
        if estado["after_id"] is not None:
            try:
                ventana.after_cancel(estado["after_id"])
            except Exception:
                pass
            estado["after_id"] = None
        for id_t in list(temporizadores_brillo.values()):
            try:
                ventana.after_cancel(id_t)
            except Exception:
                pass
        temporizadores_brillo.clear()

    def accion_reiniciar():
        """Restablece la transformación, el giro y la cámara."""
        iluminar_control(btn_reiniciar, None, COLOR_BOTON, COLOR_TEXTO, None, COLOR_BOTON_HOVER)
        estado["tx"] = 0.0
        estado["ty"] = 0.0
        estado["tz"] = 0.0
        estado["rx"] = 0.0
        estado["ry"] = 0.0
        estado["rz"] = 0.0
        estado["auto_rx"] = False
        estado["auto_ry"] = False
        estado["auto_rz"] = False
        estado["escala"] = 1.0
        estado["cam_pitch"] = 20.0
        estado["cam_yaw"] = -28.0
        estado["cam_zoom"] = 1.0
        sincronizar_botones_auto()
        actualizar_limites_camara()
        actualizar_ejes_y_rejilla()
        actualizar_escena()

    def accion_capturar():
        """Guarda el estado actual y toma la captura RGB del visor."""
        if estado["cerrando"]:
            return
        estado["cerrando"] = True
        _cancelar_temporizadores()

        if estado_guardado is not None:
            estado_guardado.clear()
            for k in (
                "tx", "ty", "tz",
                "rx", "ry", "rz",
                "escala",
                "cam_pitch", "cam_yaw", "cam_zoom",
            ):
                estado_guardado[k] = estado[k]
            # Al volver de la captura, pausar el giro automático para conservar la pose exacta capturada
            estado_guardado["auto_rx"] = False
            estado_guardado["auto_ry"] = False
            estado_guardado["auto_rz"] = False
            estado_guardado["matriz_visible"] = bool(estado_matriz.get("visible", False))

        era_visible = estado_matriz["visible"]
        if era_visible:
            hud_card.set_visible(False)
            for t in hud_encabezados_col:
                t.set_visible(False)
            for t in hud_valores.values():
                t.set_visible(False)

        canvas_mpl.draw()
        buffer_rgba = np.asarray(canvas_mpl.buffer_rgba())
        rgb = buffer_rgba[:, :, :3].copy()
        # En macOS (pantallas Retina), la conversión de puntos lógicos a píxeles de Tkinter
        # produce una división fraccionaria del ancho restante (~853.5 px al maximizar).
        # Si el sistema trunca a 853 en vez de 854, se agrega una columna blanca de fondo
        # para conservar los 854x681 esperados sin alterar otros sistemas ni tamaños de ventana.
        if sys.platform == "darwin" and rgb.shape[0] == 681 and rgb.shape[1] == 853:
            borde_der = np.full((681, 1, 3), 255, dtype=np.uint8)
            rgb = np.concatenate([rgb, borde_der], axis=1)
        captura_resultado["rgb"] = rgb
        captura_resultado["accion"] = "captura"
        finalizado.set(True)

    def accion_volver():
        if estado["cerrando"]:
            return
        estado["cerrando"] = True
        _cancelar_temporizadores()
        captura_resultado["accion"] = "volver"
        captura_resultado["rgb"] = None
        finalizado.set(True)

    def al_cerrar():
        estado["cerrando"] = True
        _cancelar_temporizadores()
        captura_resultado["rgb"] = None
        finalizado.set(True)

    def al_presionar_tecla(event):
        if estado["cerrando"]:
            return
        tecla = (event.keysym or "").lower()
        caracter = getattr(event, "char", "") or ""
        shift_activo = bool(getattr(event, "state", 0) & 0x0001)
        paso_rot = -10.0 if shift_activo else 10.0

        if tecla == "p":
            accion_capturar()
            return
        if tecla == "space":
            # Si hay algún eje en auto-giro, pausa todos; si están todos detenidos, reanuda giro en Y
            hay_giro = estado.get("auto_rx", False) or estado.get("auto_ry", False) or estado.get("auto_rz", False)
            if hay_giro:
                estado["auto_rx"] = False
                estado["auto_ry"] = False
                estado["auto_rz"] = False
            else:
                estado["auto_ry"] = True
            sincronizar_botones_auto()
            return
        if tecla == "r":
            accion_reiniciar()
            iluminar_control(btn_reiniciar, None, COLOR_BOTON, COLOR_TEXTO, None)
            return

        # Alternar giro continuo automático por eje con Ctrl+X / Ctrl+Y / Ctrl+Z (o Cmd en macOS)
        ctrl_cmd = bool(getattr(event, "state", 0) & 0x0004 or getattr(event, "state", 0) & 0x0008)
        if ctrl_cmd and tecla in ("x", "y", "z"):
            toggle_auto_eje(f"auto_r{tecla}")
            return

        # Rotación manual en X, Y, Z (Shift invierte el sentido)
        if tecla in ("x", "y", "z"):
            clave_r = f"r{tecla}"
            estado[clave_r] = _normalizar_angulo(estado[clave_r] + paso_rot)
            ctrl = controles_rot[clave_r]
            if shift_activo:
                iluminar_control(ctrl["btn_menos"], ctrl["badge_menos"])
            else:
                iluminar_control(ctrl["btn_mas"], ctrl["badge_mas"])
        # Escalamiento directo a 2.0× (doble), 0.5× (mitad) y 1.0× (base)
        elif tecla in ("plus", "equal", "kp_add") or caracter == "+":
            estado["escala"] = 2.0
            iluminar_control(botones_escala[2.0], badge_esc_20, COLOR_ACENTO_SUAVE, COLOR_ACENTO_HOVER, None)
        elif tecla in ("minus", "kp_subtract") or caracter == "-":
            estado["escala"] = 0.5
            iluminar_control(botones_escala[0.5], badge_esc_05, COLOR_ACENTO_SUAVE, COLOR_ACENTO_HOVER, None)
        elif tecla in ("1", "kp_1") or caracter == "1":
            estado["escala"] = 1.0
            iluminar_control(botones_escala[1.0], badge_esc_10, COLOR_ACENTO_SUAVE, COLOR_ACENTO_HOVER, None)
        # Traslación espacial con flechas (X, Y) y Q/E (Z) calibrada a [-3.6, +3.6]
        elif tecla == "left":
            estado["tx"] = float(np.clip(estado["tx"] - 0.3, -3.6, 3.6))
            ctrl = controles_tras["tx"]
            iluminar_control(ctrl["btn_menos"], ctrl["badge_menos"])
        elif tecla == "right":
            estado["tx"] = float(np.clip(estado["tx"] + 0.3, -3.6, 3.6))
            ctrl = controles_tras["tx"]
            iluminar_control(ctrl["btn_mas"], ctrl["badge_mas"])
        elif tecla == "up":
            estado["ty"] = float(np.clip(estado["ty"] + 0.3, -3.6, 3.6))
            ctrl = controles_tras["ty"]
            iluminar_control(ctrl["btn_mas"], ctrl["badge_mas"])
        elif tecla == "down":
            estado["ty"] = float(np.clip(estado["ty"] - 0.3, -3.6, 3.6))
            ctrl = controles_tras["ty"]
            iluminar_control(ctrl["btn_menos"], ctrl["badge_menos"])
        elif tecla == "q":
            estado["tz"] = float(np.clip(estado["tz"] - 0.3, -3.6, 3.6))
            ctrl = controles_tras["tz"]
            iluminar_control(ctrl["btn_menos"], ctrl["badge_menos"])
        elif tecla == "e":
            estado["tz"] = float(np.clip(estado["tz"] + 0.3, -3.6, 3.6))
            ctrl = controles_tras["tz"]
            iluminar_control(ctrl["btn_mas"], ctrl["badge_mas"])
        else:
            return

        actualizar_escena()

    # Control de cámara con ratón (rotar vista y zoom)
    def iniciar_arrastre(event):
        estado["arrastre_x"] = event.x
        estado["arrastre_y"] = event.y

    def mover_arrastre(event):
        dx = event.x - estado["arrastre_x"]
        dy = event.y - estado["arrastre_y"]
        estado["arrastre_x"] = event.x
        estado["arrastre_y"] = event.y
        estado["cam_yaw"] += dx * 0.5
        estado["cam_pitch"] = float(np.clip(estado["cam_pitch"] + dy * 0.5, -80.0, 80.0))
        actualizar_ejes_y_rejilla()
        actualizar_escena()

    def rueda_zoom(event):
        delta = getattr(event, "delta", 0)
        num = getattr(event, "num", None)
        factor = 1.0
        if delta != 0:
            if sys.platform == "darwin":
                factor = 1.08 if delta < 0 else 0.92
            else:
                factor = 1.08 if delta > 0 else 0.92
        elif num == 4:
            factor = 1.08
        elif num == 5:
            factor = 0.92
        if factor != 1.0:
            estado["cam_zoom"] = float(np.clip(estado["cam_zoom"] * factor, 0.35, 3.5))
            actualizar_limites_camara()
            actualizar_escena()

    # Botones derechos de la cabecera
    btn_reiniciar = ctk.CTkButton(
        lado_der,
        text="",
        image=ico_reiniciar,
        width=42,
        height=38,
        corner_radius=19,
        fg_color=COLOR_BOTON,
        hover_color=COLOR_BOTON_HOVER,
        command=accion_reiniciar,
    )
    btn_reiniciar.pack(side="left", padx=(0, 8), pady=6)

    btn_toggle_matriz.pack(side="left", padx=(0, 8), pady=6)

    btn_capturar = ctk.CTkButton(
        lado_der,
        text="Tomar captura (P)",
        anchor="center",
        width=150,
        height=38,
        corner_radius=19,
        fg_color=COLOR_ACENTO,
        hover_color=COLOR_ACENTO_HOVER,
        text_color="#FFFFFF",
        font=(FUENTE_SANS, 12, "bold"),
        command=accion_capturar,
    )
    btn_capturar.pack(side="left", pady=6)

    # Enlace de eventos, arranque de animación y limpieza al salir
    id_tecla = ventana.bind("<KeyPress>", al_presionar_tecla)
    widget_canvas.bind("<ButtonPress-1>", iniciar_arrastre)
    widget_canvas.bind("<B1-Motion>", mover_arrastre)
    for ev_zoom in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        widget_canvas.bind(ev_zoom, rueda_zoom)

    protocolo_anterior = ventana.protocol("WM_DELETE_WINDOW", al_cerrar)

    sincronizar_botones_auto()
    actualizar_ejes_y_rejilla()
    ventana.update_idletasks()
    actualizar_limites_camara()
    actualizar_escena()
    id_conf = widget_canvas.bind(
        "<Configure>",
        lambda _e: (actualizar_limites_camara(), actualizar_escena()),
        add="+",
    )
    ventana.focus_force()
    estado["after_id"] = ventana.after(33, bucle_animacion)
    ventana.wait_variable(finalizado)

    try:
        ventana.unbind("<KeyPress>", id_tecla)
    except Exception:
        pass
    try:
        widget_canvas.unbind("<Configure>", id_conf)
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

    if captura_resultado.get("accion") == "volver":
        return "volver"
    return captura_resultado["rgb"]


if __name__ == "__main__":
    # Cubo de prueba si se ejecuta este módulo de forma independiente
    d = 1.5
    cubo = np.array(
        [
            [-d, d, d, -d, -d, d, d, -d],
            [-d, -d, d, d, -d, -d, d, d],
            [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    aristas_cubo = np.array(
        [
            [0, 1], [1, 2], [2, 3], [3, 0],
            [4, 5], [5, 6], [6, 7], [7, 4],
            [0, 4], [1, 5], [2, 6], [3, 7],
        ],
        dtype=np.intp,
    )
    img_captura = ejecutar_paso_transformaciones(cubo, aristas_cubo)
    if img_captura is not None:
        print(f"Fotograma capturado: {img_captura.shape}, dtype={img_captura.dtype}")
