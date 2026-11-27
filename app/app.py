# Importamos las librerias
import os
import re
from pathlib import Path

import gradio as gr
import joblib

# Definimos la ruta del modelo
carpeta_app = Path(__file__).resolve().parent
ruta_modelo = carpeta_app.parent / "modelos" / "modelo_toxicidad_nb.joblib"

# Buscamos el modelo junto a la app si no esta en la carpeta del proyecto
if not ruta_modelo.exists():
    ruta_modelo = carpeta_app / "modelos" / "modelo_toxicidad_nb.joblib"

# Definimos los limites de la zona de revision humana
limite_inferior = 0.45
limite_superior = 0.55

# Cargamos el modelo final
modelo = joblib.load(ruta_modelo)


def limpiar_texto(texto):
    # Pasamos el texto a minusculas
    texto = texto.lower()
    # Quitamos los enlaces
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    # Quitamos las menciones de usuarios
    texto = re.sub(r"@\w+", " ", texto)
    # Quitamos los signos, emojis, numeros y guiones bajos
    texto = re.sub(r"[^\w\s]|[\d_]", " ", texto)
    # Quitamos los espacios de mas
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def clasificar_texto(texto):
    # Limpiamos el texto
    texto_limpio = limpiar_texto(texto)
    # Revisamos que el texto no quede vacio
    if texto_limpio == "":
        return "Escribe un comentario para clasificarlo", None
    # Calculamos la probabilidad de cada clase
    probabilidad_toxico = modelo.predict_proba([texto_limpio])[0, 1]
    probabilidades = {"Toxico": probabilidad_toxico, "No toxico": 1 - probabilidad_toxico}
    # Asignamos la decision segun la zona
    if probabilidad_toxico < limite_inferior:
        decision = "No toxico"
    elif probabilidad_toxico > limite_superior:
        decision = "Toxico"
    else:
        decision = "Dudoso, requiere revision humana"
    return decision, probabilidades


def limpiar_campos():
    # Vaciamos la entrada y los resultados
    return "", "", None


# Creamos la interfaz
with gr.Blocks(title="Detector de toxicidad") as interfaz:
    gr.Markdown("# Detector de toxicidad en comentarios")
    gr.Markdown("Modelo TF-IDF con Naive Bayes entrenado con el dataset TextDetox en español. "
                "Si la probabilidad de toxico esta entre 45% y 55%, el comentario se marca para revision humana.")
    with gr.Row():
        with gr.Column():
            entrada = gr.Textbox(lines=4, label="Comentario")
            with gr.Row():
                boton_limpiar = gr.Button("Limpiar")
                boton_clasificar = gr.Button("Clasificar", variant="primary")
        with gr.Column():
            salida_decision = gr.Textbox(label="Decision")
            salida_probabilidades = gr.Label(num_top_classes=2, label="Probabilidades", show_heading=False)
    gr.Examples(
        examples=[
            ["Muchas gracias por compartir la informacion, me sirvio bastante"],
            ["Eres un idiota, nadie quiere leer tus estupideces"],
            ["No estoy de acuerdo con tu opinion pero la respeto"]
        ],
        inputs=entrada,
        label="Ejemplos"
    )
    # Conectamos los botones con sus funciones
    boton_clasificar.click(fn=clasificar_texto, inputs=entrada,
                           outputs=[salida_decision, salida_probabilidades])
    boton_limpiar.click(fn=limpiar_campos, outputs=[entrada, salida_decision, salida_probabilidades])

# Lanzamos la aplicacion
if __name__ == "__main__":
    puerto = os.environ.get("PORT")
    if puerto:
        interfaz.launch(server_name="0.0.0.0", server_port=int(puerto))
    else:
        interfaz.launch()