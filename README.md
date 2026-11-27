# Detector de toxicidad en comentarios

Actividad 4.1. Diseño, entrenamiento y despliegue de un modelo inteligente en entorno simulado o productivo.
Aprendizaje Automatico Avanzado, Unidad 4. Maestria en Inteligencia Artificial.

Autor: Simon Sandoval Catalan

## Descripcion

Pipeline de aprendizaje supervisado que clasifica comentarios en español como toxicos o no toxicos.
Se compararon dos modelos, TF-IDF con Naive Bayes y TF-IDF con Random Forest. El modelo final es
Naive Bayes, y se despliega en una interfaz web hecha con Gradio.

## Enlaces

- Aplicacion en linea: https://detector-toxicidad.onrender.com
  (si nadie la ha usado en un rato, tarda cerca de un minuto en abrir, porque el plan gratuito de Render la apaga sin uso)
- Repositorio: https://github.com/SSC-MIA/detector-toxicidad

## Dataset

Multilingual Toxicity Dataset de TextDetox, parte en español (textdetox/multilingual_toxicity_dataset, split "es"),
con 5000 textos etiquetados como toxicos (1) o no toxicos (0). El notebook lo descarga de Hugging Face al ejecutarse
y lo guarda en data/original. La version limpia se guarda en data/limpio.

## Estructura del proyecto

- app/app.py: aplicacion de Gradio
- data/original y data/limpio: datos (se generan al correr el notebook)
- documentacion: reporte de la actividad
- modelos: modelo final de Naive Bayes (modelo_toxicidad_nb.joblib)
- notebooks/pipeline_toxicidad.ipynb: pipeline completo
- notebooks/diagnostico_palabras.py: diagnostico del aporte de cada palabra a la prediccion
- resultados/graficas: graficas generadas por el notebook
- resultados/capturas: capturas de la aplicacion
- requirements.txt: librerias y versiones

## Requisitos

- Python 3.13
- Las librerias de requirements.txt, con las versiones exactas. El modelo guardado con joblib solo carga
  con la misma version de scikit-learn con la que se entreno (1.9.1).

## Como ejecutar el proyecto

1. Crear y activar un entorno con Python 3.13, por ejemplo con conda:

       conda create -n toxicidad python=3.13
       conda activate toxicidad

2. Instalar las librerias desde la carpeta del proyecto:

       pip install -r requirements.txt

3. Abrir notebooks/pipeline_toxicidad.ipynb en VS Code o Jupyter, elegir el kernel del entorno toxicidad
   y ejecutar todas las celdas. El notebook descarga los datos, los limpia, entrena y evalua los dos modelos,
   guarda las graficas y guarda los modelos en la carpeta modelos.

4. Ejecutar la aplicacion desde la carpeta del proyecto:

       python app/app.py

   y abrir en el navegador la direccion que aparece (http://127.0.0.1:7860).

5. Para ver el diagnostico de palabras (requiere haber corrido antes el notebook):

       python notebooks/diagnostico_palabras.py

## Como probar la interfaz

Escribir un comentario en español y dar clic en Clasificar. La aplicacion muestra la decision y la
probabilidad de cada clase:

- Probabilidad de toxico menor a 45%: No toxico
- Entre 45% y 55%: Dudoso, requiere revision humana
- Mayor a 55%: Toxico

Abajo hay tres ejemplos que se pueden probar con un clic.

## Resultados principales

| Modelo        | Exactitud | Precision | Recall | F1     |
|---------------|-----------|-----------|--------|--------|
| Naive Bayes   | 0.8010    | 0.7712    | 0.8560 | 0.8114 |
| Random Forest | 0.7460    | 0.7847    | 0.6780 | 0.7275 |

Metricas de la clase toxica en el conjunto de prueba (1000 textos).

## Notas

- La plataforma de entrega acepta archivos de hasta 5 MB, por eso el archivo comprimido no incluye la carpeta
  data ni el modelo de Random Forest (69.78 MB). Los dos se generan al correr el notebook.
- La semilla aleatoria es 83 en todo el proyecto.
- En otra computadora, Naive Bayes da los mismos resultados. Random Forest puede elegir otra combinacion de
  hiperparametros, porque dos de ellas quedaron practicamente empatadas en la validacion cruzada.
- Los archivos .joblib pueden ejecutar codigo al abrirse. Solo deben cargarse si vienen de una fuente confiable.