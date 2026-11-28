# Generador de logotipo 3D animado y posprocesado

Aplicación interactiva desarrollada en Python para el diseño vectorial de figuras con curvas de Bézier, extrusión a malla tridimensional, transformaciones geométricas mediante matrices homogéneas $4 \times 4$ y posprocesamiento de imagen en mapas de bits.

Todo el procesamiento matricial y espacial opera directamente sobre arreglos de NumPy, sin recurrir a funciones automáticas de dibujo ni operaciones de OpenCV para las transformaciones o los filtros.

## Datos del proyecto

- **Institución:** Instituto Tecnológico Superior de Progreso
- **Carrera:** Ingeniería en Sistemas Computacionales
- **Asignatura:** Graficación
- **Estudiante:** Cauich Pat Pedro Antonio
- **Docente:** Mtro. Ulises Morales Ramírez

## Enlaces

- **Video de demostración:** [Ver en Google Drive](https://drive.google.com/drive/folders/1ksGTBEdb8gSrcK1RidxOHbJgvNIVGVBR?usp=sharing)
- **Repositorio:** [PurplePenguin777/Proyecto-final-de-graficaci-n](https://github.com/PurplePenguin777/Proyecto-final-de-graficaci-n)

## Estructura del proyecto

El código está organizado en cuatro módulos conectados entre sí que comparten arreglos de NumPy dentro de una sola ventana:

- `main.py`: coordina el flujo general entre etapas, desactiva atajos internos de Matplotlib que puedan interferir con la navegación y conserva los datos en memoria al regresar o avanzar entre pasos.
- `bezier.py` (etapa 1): captura puntos de control en un plano cartesiano interactivo, evalúa curvas cúbicas continuas con la base polinómica de Bernstein y extruye el contorno hacia dos planos de profundidad ($z = -1$ y $z = +1$) para generar vértices homogéneos de tamaño $(4, 2N)$ y sus aristas.
- `transformaciones.py` (etapa 2): construye las matrices homogéneas $4 \times 4$ de traslación, escalamiento y rotación ($R_x$, $R_y$, $R_z$), encadena las operaciones con `np.dot` en el orden $T \cdot R_z \cdot R_y \cdot R_x \cdot S$, ofrece animación y control interactivo por teclado, y captura el fotograma RGB al pulsar `P`.
- `imagen_raster.py` (etapa 3): procesa la captura en tres paneles comparativos (original RGB, escala de grises con norma UIT-R BT.601 y escalado al doble mediante mapeo inverso bilineal), calcula los pesos en memoria RAM y archivo BMP sin compresión, y permite exportar en PNG o BMP.

## Requisitos e instalación

El proyecto requiere Python 3.10 o superior y las bibliotecas indicadas:

```bash
pip install numpy matplotlib pillow customtkinter
```

Para ejecutar la aplicación:

```bash
python3 main.py
```

## Flujo de uso

### 1. Etapa 1: diseño vectorial 2D y extrusión

Haz clic sobre el lienzo para marcar los puntos de control del logotipo (mínimo 7 para dos curvas cúbicas conectadas). Al colocar un punto ancla sobre el origen $P_0$, el contorno se cierra magnéticamente y se activa el botón para extruir.

<p align="center">
  <img src="assets/paso1.png" alt="Etapa 1: diseño 2D con curvas de Bézier" width="90%">
</p>

### 2. Etapa 2: motor 3D y transformaciones geométricas

Interactúa con el sólido en el espacio tridimensional mediante la barra lateral o el teclado:

- **Rotación:** teclas `X`, `Y`, `Z` (mantener `Shift` invierte el sentido). `Ctrl+X`, `Ctrl+Y` o `Ctrl+Z` activan el giro automático de cada eje y `Space` pausa o reanuda.
- **Escalamiento:** teclas `+` ($2.0\times$), `-` ($0.5\times$) y `1` ($1.0\times$).
- **Traslación:** flechas de dirección para los ejes $X$ e $Y$; teclas `Q` y `E` para el eje $Z$.
- **Captura:** tecla `P` para registrar el fotograma actual y pasar al posprocesamiento.

<p align="center">
  <img src="assets/paso2.png" alt="Etapa 2: motor 3D y matriz modelo 4x4" width="90%">
</p>

### 3. Etapa 3: posprocesamiento de imagen en mapa de bits

Observa los tres paneles con la imagen original, la escala de grises y el escalado $2\times$, revisa los pesos calculados en memoria y disco, o presiona el botón de guardado para exportar individualmente o en conjunto en formato PNG o BMP.

<p align="center">
  <img src="assets/paso3.png" alt="Etapa 3: posprocesamiento y filtros de imagen" width="90%">
</p>
