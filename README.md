# Detección de roya amarilla en trigo con aprendizaje automático

Código y resultados de la tesis **"Desarrollo de sistema de detección de roya amarilla en trigo mediante aprendizaje automático aplicado a imágenes"**, de Vidal Adiel Dulanto Ostos (Ingeniería Electrónica, Pontificia Universidad Católica del Perú, 2026).

El trabajo clasifica hojas de trigo en seis niveles de infección (0, R, MR, MRMS, MS y S) con MobileNetV2 y transferencia de aprendizaje, evalúa el efecto de la fuga de datos en el conjunto Yellow-Rust-19, prueba el modelo en imágenes de campo, lo prepara para un nodo de borde (ONNX y 8 bits) y verifica el flujo de datos de una arquitectura IoT con un prototipo en software.

## Contenido

| Carpeta | Contenido |
|---|---|
| `notebooks/entrenamiento_final_roya.ipynb` | Cuaderno principal de Google Colab (experimentos E3 a E9, análisis del umbral y figuras) |
| `notebooks/comparacion_arquitecturas_roya.ipynb` | Cuaderno de comparación de entradas y arquitecturas (E1 y E2) |
| `resultados/` | Particiones, historiales, métricas por entrenamiento, matrices de confusión, latencias y resultados del prototipo |
| `scripts/` | Generación de las figuras de resultados de la tesis |
| `DATOS.md` | Origen de los conjuntos de datos y cómo obtenerlos |

## Cómo repetir los experimentos

1. Descargar los conjuntos de datos según `DATOS.md` y colocarlos en Google Drive.
2. Abrir `notebooks/entrenamiento_final_roya.ipynb` en Google Colab con una GPU.
3. Ejecutar las celdas en orden. Las semillas empleadas son 42, 43 y 44.
4. Las celdas 11 en adelante pueden ejecutarse por separado después de las celdas 1 a 8. La celda 16 corresponde a una exploración del conjunto WFD2020 que no se empleó en la tesis.

Cada entrenamiento guarda en `resultados/<experimento>_seed<semilla>/` la partición usada (`particion.csv`), el historial por época (`historial.csv`) y las métricas en el grupo de prueba (`metricas.json`).

Las figuras de resultados se regeneran con:

```
python scripts/figs_v2.py resultados figuras
```

## Entorno

Google Colab con GPU NVIDIA Tesla T4, PyTorch 2.14.1 y torchvision 0.29.1.

## Resumen de resultados

| Experimento | Exactitud (6 niveles) |
|---|---|
| E3: modelo final, partición por grupos | 68,4 ± 0,5 % |
| E5: protocolo de la literatura (partición aleatoria) | 87,3 ± 0,7 % |
| E9: mismas imágenes aumentadas, por grupos | 71,1 ± 1,3 % |
| E9: mismas imágenes aumentadas, aleatoria | 86,1 ± 0,3 % |

## Licencia

El código se distribuye bajo la licencia MIT. Los conjuntos de datos conservan las licencias de sus autores.
