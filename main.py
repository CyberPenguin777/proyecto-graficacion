# Universidad: Instituto Tecnológico Superior de Progreso
# Carrera: Ingeniería en Sistemas Computacionales
# Asignatura: Graficación
# Alumno: Cauich Pat Pedro Antonio

"""
Archivo principal: conecta los 3 módulos (bezier.py -> transformaciones.py -> imagen_raster.py)
pasando arreglos de NumPy entre pasos dentro de una sola ventana.
"""

import sys
import gc
from pathlib import Path


def _verificar_dependencias():
    """Comprueba que las bibliotecas requeridas estén disponibles antes de iniciar."""
    faltantes = []
    for paquete in ("numpy", "matplotlib", "PIL", "customtkinter"):
        try:
            __import__(paquete)
        except ImportError:
            faltantes.append("pillow" if paquete == "PIL" else paquete)

    if faltantes:
        print("\nFaltan paquetes requeridos:", ", ".join(faltantes))
        print("Instálalos con: python3 -m pip install", " ".join(faltantes), "\n")
        sys.exit(1)


_verificar_dependencias()

# Asegurar importación relativa a la carpeta del proyecto
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
import customtkinter as ctk

from bezier import ejecutar_paso_bezier
from transformaciones import ejecutar_paso_transformaciones
from imagen_raster import ejecutar_paso_raster


def _configurar_matplotlib():
    """Desactiva atajos de teclado internos de Matplotlib para no interferir con el Paso 2."""
    matplotlib.rcParams["toolbar"] = "None"
    for clave in list(matplotlib.rcParams.keys()):
        if clave.startswith("keymap."):
            matplotlib.rcParams[clave] = []


def _maximizar_ventana(ventana: ctk.CTk):
    """Maximiza la ventana de forma compatible con macOS, Windows y Linux."""
    try:
        ventana.state("zoomed")
    except Exception:
        try:
            ventana.attributes("-zoomed", True)
        except Exception:
            pass


def main():
    """Ejecuta el flujo completo: Paso 1 (Bézier) -> Paso 2 (3D) -> Paso 3 (Mapa de bits)."""
    _configurar_matplotlib()

    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")

    ventana = ctk.CTk()
    ventana.title("Proyecto final — Generador de logotipo 3D")
    ventana.geometry("1280x780")
    ventana.minsize(1120, 660 if sys.platform.startswith("win") else 720)
    ventana.configure(fg_color="#FAFAFC")
    _maximizar_ventana(ventana)

    try:
        puntos_memoria: list[list[float]] = []
        estado_3d_memoria: dict[str, object] = {}

        while True:
            # Paso 1: diseño vectorial y extrusión a vértices homogéneos 3D
            vertices_3d, aristas = ejecutar_paso_bezier(
                ventana,
                puntos_iniciales=puntos_memoria,
                puntos_guardados=puntos_memoria,
            )
            if vertices_3d is None or aristas is None:
                break

            # Flujo entre Paso 2 (motor 3D) y Paso 3 (comparativa de mapa de bits)
            volver_a_paso1 = False
            while True:
                resultado_3d = ejecutar_paso_transformaciones(
                    vertices_3d,
                    aristas,
                    ventana,
                    estado_guardado=estado_3d_memoria,
                )
                if resultado_3d is None:
                    return
                if isinstance(resultado_3d, str) and resultado_3d == "volver":
                    volver_a_paso1 = True
                    estado_3d_memoria.clear()
                    gc.collect()
                    break

                accion = ejecutar_paso_raster(resultado_3d, ventana)
                if accion != "volver":
                    return
                gc.collect()

            if not volver_a_paso1:
                break
    finally:
        try:
            if ventana.winfo_exists():
                ventana.destroy()
        except Exception:
            pass


if __name__ == "__main__":
    main()

