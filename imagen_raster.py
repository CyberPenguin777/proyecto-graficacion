# Universidad: Instituto Tecnológico Superior de Progreso
# Carrera: Ingeniería en Sistemas Computacionales
# Asignatura: Graficación
# Alumno: Cauich Pat Pedro Antonio

"""
Módulo 3: procesamiento de mapa de bits 100% vectorizado con NumPy.
Calcula el peso teórico en MB sin compresión, convierte a escala de grises
con la norma ITU-R BT.601 y escala al doble (2x) por mapeo inverso bilineal.
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Any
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


def calcular_metricas_imagen(
    ancho: int,
    alto: int,
    bits_por_pixel: int = 24,
    es_paleta_grises: bool = False,
) -> dict[str, Any]:
    """
    Calcula las métricas de memoria RAM y de archivo BMP sin compresión.

    En el formato BMP cada fila debe medir un múltiplo de 4 bytes (alineación DWORD):
    Stride = ((ancho * bytes_por_pixel + 3) // 4) * 4
    """
    ancho = int(ancho)
    alto = int(alto)
    bits_por_pixel = int(bits_por_pixel)
    total_pixeles = ancho * alto
    total_bits = total_pixeles * bits_por_pixel
    bytes_ram = total_bits // 8
    peso_ram_mb = bytes_ram / (1024.0 * 1024.0)

    bytes_por_pixel = bits_por_pixel // 8
    stride = ((ancho * bytes_por_pixel + 3) // 4) * 4
    tam_cabecera = 54 + (1024 if es_paleta_grises else 0)
    bytes_archivo = tam_cabecera + (stride * alto)
    peso_archivo_mb = bytes_archivo / (1024.0 * 1024.0)

    # Texto uniforme de 3 líneas para la interfaz gráfica (UI)
    texto_ui = (
        f"{ancho} × {alto} píxeles\n"
        f"{peso_ram_mb:.4f} MB en RAM ({bytes_ram:,} bytes)\n"
        f"{peso_archivo_mb:.4f} MB en disco ({bytes_archivo:,} bytes)"
    )

    return {
        "ancho": ancho,
        "alto": alto,
        "bits_por_pixel": bits_por_pixel,
        "total_pixeles": total_pixeles,
        "total_bits": total_bits,
        "bytes_ram": bytes_ram,
        "peso_ram_mb": peso_ram_mb,
        "bytes_archivo": bytes_archivo,
        "peso_archivo_mb": peso_archivo_mb,
        "texto_ui": texto_ui,
    }


def calcular_peso_megabytes(
    imagen_rgb: np.ndarray,
    bits_por_pixel: int = 24,
    imprimir: bool = True,
) -> dict[str, Any]:
    """
    Obtiene el peso en RAM y en BMP de los tres paneles y muestra el resumen en la terminal.
    """
    alto, ancho = imagen_rgb.shape[:2]

    # Métricas para los tres paneles: original, grises y 2x
    m_orig = calcular_metricas_imagen(ancho, alto, bits_por_pixel=24, es_paleta_grises=False)
    m_gris = calcular_metricas_imagen(ancho, alto, bits_por_pixel=8, es_paleta_grises=True)
    m_2x = calcular_metricas_imagen(ancho * 2, alto * 2, bits_por_pixel=24, es_paleta_grises=False)

    if imprimir:
        sep = "=" * 78
        subsep = "-" * 78
        print()
        print(sep)
        print("  Procesamiento de mapa de bits y cálculo de almacenamiento")
        print("  (Convención: 1 MB = 1,048,576 bytes)")
        print(sep)

        print("\n1. Imagen original (RGB)")
        print(subsep)
        print(f"  • Resolución (W × H):            {m_orig['ancho']} × {m_orig['alto']} píxeles")
        print(f"  • Total de píxeles:              {m_orig['total_pixeles']:,} píxeles")
        print(f"  • Profundidad de color:          {m_orig['bits_por_pixel']} bits por píxel (8 bits por canal R, G, B)")
        print(f"  • Total de bits calculados:      {m_orig['total_bits']:,} bits")
        print(f"  • Peso en memoria RAM:           {m_orig['peso_ram_mb']:.4f} MB ({m_orig['bytes_ram']:,} bytes)")
        print(f"  • Peso en disco (archivo BMP):   {m_orig['peso_archivo_mb']:.4f} MB ({m_orig['bytes_archivo']:,} bytes)")

        print("\n2. Imagen en escala de grises (norma ITU-R BT.601)")
        print(subsep)
        print(f"  • Ecuación de luminancia:        Y = 0.299·R + 0.587·G + 0.114·B")
        print(f"  • Resolución (W × H):            {m_gris['ancho']} × {m_gris['alto']} píxeles")
        print(f"  • Total de píxeles:              {m_gris['total_pixeles']:,} píxeles")
        print(f"  • Profundidad de color:          {m_gris['bits_por_pixel']} bits por píxel (1 canal monocromático Y)")
        print(f"  • Total de bits calculados:      {m_gris['total_bits']:,} bits")
        print(f"  • Peso en memoria RAM:           {m_gris['peso_ram_mb']:.4f} MB ({m_gris['bytes_ram']:,} bytes)")
        print(f"  • Peso en disco (archivo BMP):   {m_gris['peso_archivo_mb']:.4f} MB ({m_gris['bytes_archivo']:,} bytes)")

        print("\n3. Imagen escalada al doble (2× mediante mapeo inverso)")
        print(subsep)
        print(f"  • Algoritmo de remuestreo:       Mapeo inverso con interpolación bilineal vectorizada")
        print(f"  • Resolución escalada (2W × 2H): {m_2x['ancho']} × {m_2x['alto']} píxeles (4× el área de píxeles)")
        print(f"  • Total de píxeles:              {m_2x['total_pixeles']:,} píxeles")
        print(f"  • Profundidad de color:          {m_2x['bits_por_pixel']} bits por píxel (8 bits por canal R, G, B)")
        print(f"  • Total de bits calculados:      {m_2x['total_bits']:,} bits")
        print(f"  • Peso en memoria RAM:           {m_2x['peso_ram_mb']:.4f} MB ({m_2x['bytes_ram']:,} bytes)")
        print(f"  • Peso en disco (archivo BMP):   {m_2x['peso_archivo_mb']:.4f} MB ({m_2x['bytes_archivo']:,} bytes)")

        print()
        print(sep)
        print()
        print("  Nota: El peso en RAM corresponde al bitmap puro en memoria (W × H × bpp).")
        print("  El peso en disco incluye la estructura de cabecera y alineación estándar de archivo BMP sin compresión.")
        print()
        print(sep)
        print()

    return {
        "orig": m_orig,
        "gris": m_gris,
        "dos_x": m_2x,
        # Claves de compatibilidad
        "ancho": m_orig["ancho"],
        "alto": m_orig["alto"],
        "total_pixeles": m_orig["total_pixeles"],
        "total_bits": m_orig["total_bits"],
        "total_bytes": m_orig["bytes_ram"],
        "peso_mb": m_orig["peso_ram_mb"],
        "peso_gris_mb": m_gris["peso_ram_mb"],
        "peso_2x_mb": m_2x["peso_ram_mb"],
        "bytes_bmp_orig": m_orig["bytes_archivo"],
        "bytes_bmp_gris": m_gris["bytes_archivo"],
        "bytes_bmp_2x": m_2x["bytes_archivo"],
    }


def convertir_grises_bt601(imagen_rgb: np.ndarray) -> np.ndarray:
    """
    Convierte una imagen RGB a escala de grises usando la norma UIT-R BT.601
    (Y = 0.299R + 0.587G + 0.114B) de forma vectorizada, sin ciclos por píxel
    ni copias previas en float32.
    """
    if imagen_rgb.ndim == 2:
        return imagen_rgb.copy()

    pesos_bt601 = np.array([0.299, 0.587, 0.114], dtype=np.float32)

    # Multiplica directamente los canales RGB por los pesos BT.601 sin duplicar la imagen en memoria
    luminancia = np.dot(imagen_rgb[:, :, :3], pesos_bt601)
    return np.clip(np.round(luminancia), 0, 255).astype(np.uint8)


def redimensionar_2x_bilineal(imagen: np.ndarray) -> np.ndarray:
    """
    Duplica el tamaño de la imagen (2x) con mapeo inverso e interpolación
    bilineal en dos pasadas (primero horizontal y luego vertical), sin ciclos for.
    """
    alto_orig, ancho_orig = imagen.shape[:2]
    alto_nuevo, ancho_nuevo = alto_orig * 2, ancho_orig * 2
    img_float = imagen.astype(np.float32)

    # Fase horizontal (mapeo inverso con alineación al centro de píxel): H x W -> H x 2W
    x_dest = np.arange(ancho_nuevo, dtype=np.float32)
    x_origen = (x_dest + 0.5) * 0.5 - 0.5
    x0 = np.clip(np.floor(x_origen).astype(np.intp), 0, ancho_orig - 1)
    x1 = np.clip(x0 + 1, 0, ancho_orig - 1)
    dx = np.clip(x_origen - x0, 0.0, 1.0)

    if imagen.ndim == 3:
        dx = dx[None, :, None]
        inter_horizontal = (1.0 - dx) * img_float[:, x0] + dx * img_float[:, x1]
    else:
        dx = dx[None, :]
        inter_horizontal = (1.0 - dx) * img_float[:, x0] + dx * img_float[:, x1]

    # Fase vertical (mapeo inverso sobre la tabla intermedia): H x 2W -> 2H x 2W
    y_dest = np.arange(alto_nuevo, dtype=np.float32)
    y_origen = (y_dest + 0.5) * 0.5 - 0.5
    y0 = np.clip(np.floor(y_origen).astype(np.intp), 0, alto_orig - 1)
    y1 = np.clip(y0 + 1, 0, alto_orig - 1)
    dy = np.clip(y_origen - y0, 0.0, 1.0)

    if imagen.ndim == 3:
        dy = dy[:, None, None]
        resultado = (1.0 - dy) * inter_horizontal[y0, :] + dy * inter_horizontal[y1, :]
    else:
        dy = dy[:, None]
        resultado = (1.0 - dy) * inter_horizontal[y0, :] + dy * inter_horizontal[y1, :]

    return np.clip(np.round(resultado), 0, 255).astype(np.uint8)


def ejecutar_paso_raster(
    imagen_rgb: np.ndarray,
    ventana: ctk.CTk | None = None,
) -> str:
    """
    Calcula los filtros vectorizados sobre el fotograma RGB, imprime el peso en MB
    y despliega la ventana comparativa de 3 paneles (RGB, BT.601 y 2x bilineal).
    Retorna "volver" o "salir".
    """
    datos_peso = calcular_peso_megabytes(imagen_rgb, bits_por_pixel=24, imprimir=True)
    imagen_gris = convertir_grises_bt601(imagen_rgb)
    imagen_2x = redimensionar_2x_bilineal(imagen_rgb)

    es_propia = ventana is None
    if es_propia:
        ctk.set_appearance_mode("light")
        ventana = ctk.CTk()
        ventana.title("Generador de logotipo 3D — Procesamiento de mapa de bits")
        ventana.geometry("1240x760")
        ventana.minsize(1020, 640)
        ventana.configure(fg_color=COLOR_FONDO)

    accion = {"valor": "salir"}
    finalizado = tk.BooleanVar(master=ventana, value=False)

    def accion_volver():
        accion["valor"] = "volver"
        finalizado.set(True)

    def accion_guardar():
        """Abre el menú modal para exportar la comparativa completa o cada panel."""
        modal = ctk.CTkToplevel(ventana)
        modal.withdraw()  # Oculta el cuadro mientras se centra
        modal.title("Guardar")
        modal.geometry("350x235")
        modal.resizable(False, False)
        modal.transient(ventana)

        # Cierra la ventana modal al presionar Escape
        modal.bind("<Escape>", lambda _e: modal.destroy())

        # Centrar sobre la ventana principal
        modal.update_idletasks()
        vx = ventana.winfo_x()
        vy = ventana.winfo_y()
        vw = ventana.winfo_width()
        vh = ventana.winfo_height()
        mx = vx + max(0, (vw - 350) // 2)
        my = vy + max(0, (vh - 235) // 2)
        modal.geometry(f"350x235+{mx}+{my}")
        modal.configure(fg_color=COLOR_TARJETA)
        modal.deiconify()  # Se muestra directamente en su posición final sin saltos
        modal.grab_set()

        def _formatear_tamano_archivo(ruta_archivo: str) -> str:
            t_bytes = os.path.getsize(ruta_archivo)
            t_str = f"{t_bytes / (1024 * 1024):.2f} MB" if t_bytes >= 1048576 else f"{t_bytes / 1024:.1f} KB"
            return f"{t_str} ({t_bytes:,} bytes)"

        def _mostrar_confirmacion(titulo: str, mensaje: str):
            """Muestra un aviso de confirmación centrado sobre la ventana."""
            aviso = ctk.CTkToplevel(ventana)
            aviso.withdraw()
            aviso.title("")
            ancho_a, alto_a = 340, 162
            aviso.geometry(f"{ancho_a}x{alto_a}")
            aviso.resizable(False, False)
            aviso.transient(ventana)
            aviso.configure(fg_color=COLOR_TARJETA)

            aviso.bind("<Escape>", lambda _e: aviso.destroy())
            aviso.bind("<Return>", lambda _e: aviso.destroy())

            aviso.update_idletasks()
            vx = ventana.winfo_x()
            vy = ventana.winfo_y()
            vw = ventana.winfo_width()
            vh = ventana.winfo_height()
            ax_pos = vx + max(0, (vw - ancho_a) // 2)
            ay_pos = vy + max(0, (vh - alto_a) // 2)
            aviso.geometry(f"{ancho_a}x{alto_a}+{ax_pos}+{ay_pos}")

            ctk.CTkLabel(
                aviso,
                text=titulo,
                font=(FUENTE_SANS, 15, "bold"),
                text_color=COLOR_TEXTO,
                anchor="center",
            ).pack(pady=(18, 6), padx=20)

            ctk.CTkLabel(
                aviso,
                text=mensaje,
                font=(FUENTE_SANS, 13),
                text_color=COLOR_TEXTO_SUAVE,
                justify="center",
                wraplength=296,
            ).pack(pady=(0, 12), padx=22)

            ctk.CTkButton(
                aviso,
                text="Aceptar",
                font=(FUENTE_SANS, 13, "bold"),
                width=120,
                height=34,
                corner_radius=17,
                fg_color=COLOR_ACENTO,
                hover_color=COLOR_ACENTO_HOVER,
                text_color="#FFFFFF",
                command=aviso.destroy,
            ).place(relx=0.5, y=126, anchor="center")

            aviso.deiconify()
            aviso.grab_set()
            aviso.focus_set()

        def guardar_comparativa():
            """Guarda la imagen comparativa de 3 paneles."""
            modal.destroy()
            ruta = filedialog.asksaveasfilename(
                title="Guardar comparativa completa",
                defaultextension=".png",
                filetypes=[
                    ("Imagen PNG (*.png)", "*.png"),
                    ("Mapa de bits BMP (*.bmp)", "*.bmp"),
                ],
                initialfile="comparativa_filtros_3d.png",
            )
            if ruta:
                try:
                    if ruta.lower().endswith(".bmp"):
                        canvas_mpl.draw()
                        buffer_rgb = np.asarray(canvas_mpl.buffer_rgba())[:, :, :3]
                        Image.fromarray(buffer_rgb).save(ruta, format="BMP")
                    else:
                        fig.savefig(ruta, dpi=200, facecolor=COLOR_TARJETA, bbox_inches="tight")

                    peso_str = _formatear_tamano_archivo(ruta)
                    _mostrar_confirmacion(
                        "Guardado exitoso",
                        f"Se guardó «{os.path.basename(ruta)}»\n({peso_str}).",
                    )
                except Exception as err:
                    messagebox.showerror("Error al guardar", f"No se pudo guardar la imagen:\n{err}")

        def guardar_panel(nombre_panel: str, nombre_default: str, datos_img: np.ndarray):
            """Guarda un panel individual en PNG o BMP."""
            modal.destroy()
            ruta = filedialog.asksaveasfilename(
                title=f"Guardar {nombre_panel}",
                defaultextension=".png",
                filetypes=[
                    ("Imagen PNG (*.png)", "*.png"),
                    ("Mapa de bits BMP (*.bmp)", "*.bmp"),
                ],
                initialfile=nombre_default,
            )
            if ruta:
                try:
                    Image.fromarray(datos_img).save(ruta)
                    peso_str = _formatear_tamano_archivo(ruta)
                    _mostrar_confirmacion(
                        "Guardado exitoso",
                        f"Se guardó «{os.path.basename(ruta)}»\n({peso_str}).",
                    )
                except Exception as err:
                    messagebox.showerror("Error al guardar", f"No se pudo guardar la imagen:\n{err}")

        def exportar_todo():
            """Exporta todos los paneles en PNG y BMP a una carpeta."""
            modal.destroy()
            carpeta = filedialog.askdirectory(title="Seleccionar carpeta para exportar todo")
            if carpeta:
                try:
                    ruta_comp = os.path.join(carpeta, "comparativa_filtros_3d.png")
                    ruta_p1_png = os.path.join(carpeta, "panel_1_original_rgb.png")
                    ruta_p1_bmp = os.path.join(carpeta, "panel_1_original_rgb_sin_compresion.bmp")
                    ruta_p2_png = os.path.join(carpeta, "panel_2_grises_bt601.png")
                    ruta_p2_bmp = os.path.join(carpeta, "panel_2_grises_bt601_sin_compresion.bmp")
                    ruta_p3_png = os.path.join(carpeta, "panel_3_escalado_2x.png")
                    ruta_p3_bmp = os.path.join(carpeta, "panel_3_escalado_2x_sin_compresion.bmp")

                    fig.savefig(ruta_comp, dpi=200, facecolor=COLOR_TARJETA, bbox_inches="tight")
                    Image.fromarray(imagen_rgb).save(ruta_p1_png)
                    Image.fromarray(imagen_rgb).save(ruta_p1_bmp)
                    Image.fromarray(imagen_gris).save(ruta_p2_png)
                    Image.fromarray(imagen_gris).save(ruta_p2_bmp)
                    Image.fromarray(imagen_2x).save(ruta_p3_png)
                    Image.fromarray(imagen_2x).save(ruta_p3_bmp)

                    _mostrar_confirmacion(
                        "Exportación completada",
                        f"Se guardaron todas las imágenes en\n«{os.path.basename(carpeta) or carpeta}».",
                    )
                except Exception as err:
                    messagebox.showerror("Error al exportar", f"Ocurrió un error al guardar los archivos:\n{err}")

        # Opciones del cuadro de guardado
        opciones = [
            ("Comparativa (1 sola imagen)", guardar_comparativa, False),
            ("Panel 1: Original RGB", lambda: guardar_panel("Original RGB", "panel_1_original_rgb.png", imagen_rgb), False),
            ("Panel 2: Grises BT.601", lambda: guardar_panel("Grises BT.601", "panel_2_grises_bt601.png", imagen_gris), False),
            ("Panel 3: Escalado 2×", lambda: guardar_panel("Escalado 2×", "panel_3_escalado_2x.png", imagen_2x), False),
            ("Todo (en imágenes separadas)", exportar_todo, True),
        ]

        # Margen superior del menú
        ctk.CTkFrame(modal, fg_color="transparent", height=12).pack()

        for texto, comando, es_acento in opciones:
            btn = ctk.CTkButton(
                modal,
                text=texto,
                font=(FUENTE_SANS, 12, "bold"),
                text_color=COLOR_TEXTO if not es_acento else "#FFFFFF",
                fg_color=COLOR_BOTON if not es_acento else COLOR_ACENTO,
                hover_color=COLOR_BOTON_HOVER if not es_acento else COLOR_ACENTO_HOVER,
                corner_radius=10,
                height=35,
                anchor="center",
                command=comando,
            )
            btn.pack(fill="x", padx=22, pady=3)

    def accion_salir():
        accion["valor"] = "salir"
        finalizado.set(True)

    ico_volver = _crear_icono("volver", COLOR_TEXTO)
    ico_guardar = _crear_icono("guardar", COLOR_TEXTO)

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

    # Botones de la cabecera
    if not es_propia:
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
            command=accion_volver,
        )
        btn_volver.pack(side="left", padx=(0, 12), pady=6)

    ctk.CTkLabel(
        lado_izq,
        text="Paso 3: Filtros",
        font=(FUENTE_SANS, 15, "bold"),
        text_color=COLOR_TEXTO,
    ).pack(side="left", pady=8)

    lado_der = ctk.CTkFrame(cabecera_tarjeta, fg_color="transparent")
    lado_der.pack(side="right", fill="y")

    btn_guardar = ctk.CTkButton(
        lado_der,
        text=" Guardar",
        image=ico_guardar,
        compound="left",
        anchor="center",
        width=105,
        height=38,
        corner_radius=19,
        fg_color=COLOR_BOTON,
        hover_color=COLOR_BOTON_HOVER,
        text_color=COLOR_TEXTO,
        font=(FUENTE_SANS, 12, "bold"),
        command=accion_guardar,
    )
    btn_guardar.pack(side="left", padx=(0, 8), pady=6)

    btn_salir = ctk.CTkButton(
        lado_der,
        text="Finalizar",
        width=98,
        height=38,
        corner_radius=19,
        fg_color=COLOR_ACENTO,
        hover_color=COLOR_ACENTO_HOVER,
        text_color="#FFFFFF",
        font=(FUENTE_SANS, 12, "bold"),
        command=accion_salir,
    )
    btn_salir.pack(side="left", pady=6)

    # Proporción de ancho del panel 2x según la imagen
    w = datos_peso["ancho"]
    h = datos_peso["alto"]
    r_aspecto = w / max(1, h)
    ratio_ancho = float(np.clip(2.30 + (r_aspecto - 1.2738) * 1.69, 1.8, 2.8))

    # Cuadrícula 2+1: original y grises a la izquierda, 2x a la derecha
    fig = Figure(figsize=(11.5, 5.8), dpi=100, facecolor=COLOR_TARJETA)
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.0, ratio_ancho],
        left=0.04, right=0.98, top=0.94, bottom=0.15,
        wspace=0.08,
    )
    gs_izq = gs[0, 0].subgridspec(2, 1, hspace=0.55)

    ax1 = fig.add_subplot(gs_izq[0, 0])
    ax2 = fig.add_subplot(gs_izq[1, 0])
    ax3 = fig.add_subplot(gs[0, 1])

    paneles = [
        (ax1, imagen_rgb, None, "Original RGB", datos_peso["orig"]["texto_ui"]),
        (ax2, imagen_gris, "gray", "Grises BT.601", datos_peso["gris"]["texto_ui"]),
        (ax3, imagen_2x, None, "Escalado 2× bilineal", datos_peso["dos_x"]["texto_ui"]),
    ]

    for eje, img_datos, mapa_color, titulo, descripcion in paneles:
        if mapa_color is None:
            eje.imshow(img_datos)
        else:
            eje.imshow(img_datos, cmap=mapa_color, vmin=0, vmax=255)

        # Título arriba del panel
        eje.set_title(titulo, fontsize=11, fontweight="bold", color=COLOR_TEXTO, pad=5)

        # Datos de tamaño debajo de cada panel
        eje.set_xlabel(descripcion, fontsize=8.2, linespacing=1.25, fontweight="normal", color=COLOR_TEXTO, labelpad=6)

        # Ocultar ejes numéricos
        eje.set_xticks([])
        eje.set_yticks([])
        for espina in eje.spines.values():
            espina.set_color(COLOR_BORDE)
            espina.set_linewidth(1.0)

    canvas_mpl = FigureCanvasTkAgg(fig, master=tarjeta_unificada)
    canvas_mpl.get_tk_widget().pack(fill="both", expand=True, padx=16, pady=(4, 14))
    canvas_mpl.draw()

    protocolo_anterior = ventana.protocol("WM_DELETE_WINDOW", accion_salir)
    ventana.focus_force()
    ventana.wait_variable(finalizado)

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

    return accion["valor"]


if __name__ == "__main__":
    # Imagen RGB sintética de prueba si se ejecuta de forma independiente
    muestra = np.zeros((180, 240, 3), dtype=np.uint8)
    muestra[:, :, 0] = np.linspace(40, 240, 240, dtype=np.uint8)[None, :]
    muestra[:, :, 1] = np.linspace(220, 60, 180, dtype=np.uint8)[:, None]
    muestra[:, :, 2] = 160
    ejecutar_paso_raster(muestra)
