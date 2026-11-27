# Importamos las librerias
import re
from pathlib import Path

import joblib
import pandas as pd

# Definimos las rutas
carpeta_proyecto = Path(__file__).resolve().parent.parent
ruta_modelo = carpeta_proyecto / "modelos" / "modelo_toxicidad_nb.joblib"
ruta_datos = carpeta_proyecto / "data" / "limpio" / "toxicidad_es_limpio.csv"

# Cargamos el modelo y separamos sus pasos
modelo = joblib.load(ruta_modelo)
tfidf = modelo.named_steps["tfidf"]
clasificador = modelo.named_steps["clasificador"]
vocabulario = tfidf.get_feature_names_out()

# Calculamos cuanto empuja cada palabra hacia toxico
peso_palabra = clasificador.feature_log_prob_[1] - clasificador.feature_log_prob_[0]
peso_previo = clasificador.class_log_prior_[1] - clasificador.class_log_prior_[0]

# Cargamos los datos limpios para contar palabras por clase
datos = pd.read_csv(ruta_datos)


def limpiar_texto(texto):
    # Misma funcion de limpieza del notebook y de la app
    texto = texto.lower()
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    texto = re.sub(r"@\w+", " ", texto)
    texto = re.sub(r"[^\w\s]|[\d_]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def diagnosticar(texto):
    # Mostramos el aporte de cada palabra del texto
    texto_limpio = limpiar_texto(texto)
    vector = tfidf.transform([texto_limpio])
    probabilidad = modelo.predict_proba([texto_limpio])[0, 1]
    print("\nTexto:", texto)
    print("Probabilidad de toxico:", round(probabilidad, 4))
    filas = []
    for indice, valor in zip(vector.indices, vector.data):
        palabra = vocabulario[indice]
        textos_con_palabra = datos["text"].str.contains(rf"\b{palabra}\b", regex=True)
        filas.append({
            "palabra": palabra,
            "aporte_a_toxico": round(valor * peso_palabra[indice], 4),
            "textos_toxicos": int((textos_con_palabra & (datos["toxic"] == 1)).sum()),
            "textos_no_toxicos": int((textos_con_palabra & (datos["toxic"] == 0)).sum())
        })
    tabla = pd.DataFrame(filas).sort_values("aporte_a_toxico", ascending=False)
    print(tabla.to_string(index=False))
    # Mostramos las palabras que el modelo no conoce
    desconocidas = [p for p in texto_limpio.split() if p not in tfidf.vocabulary_]
    print("Palabras que no estan en el vocabulario:", desconocidas)


# Revisamos los textos de prueba
print("Aporte de las proporciones de clase:", round(peso_previo, 4))
for texto in ["Hola, ¿COMO ESTAN?",
              "Hola, ¿COMO ESTAN?, les dese o lo mejor",
              "Gracias, por su compra",
              "No estoy de acuerdo con tu opinion pero la respeto"]:
    diagnosticar(texto)