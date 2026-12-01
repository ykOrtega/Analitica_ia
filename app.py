import io
import re
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Preparación y EDA de datos", page_icon="🧹", layout="wide")

st.title("🧹 Preparación, limpieza y análisis exploratorio")
st.write(
    "Carga un archivo CSV, revisa su estructura, configura las transformaciones "
    "y compara los datos originales con los datos preparados. El archivo original "
    "no se modifica."
)

# ---------------------------------------------------------------------
# Lectura robusta del archivo
# ---------------------------------------------------------------------
def leer_csv(archivo):
    contenido = archivo.getvalue()
    errores = []
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(contenido), sep=None, engine="python", encoding=encoding)
        except Exception as exc:
            errores.append(str(exc))
    raise ValueError("No fue posible leer el CSV. Verifica el separador y la codificación.")

def convertir_numero_espanol(serie):
    """Convierte números escritos como texto y formatos numéricos comunes."""
    equivalencias = {
        "cero": "0", "uno": "1", "una": "1", "dos": "2", "tres": "3",
        "cuatro": "4", "cinco": "5", "seis": "6", "siete": "7",
        "ocho": "8", "nueve": "9", "diez": "10",
        "dos punto cinco": "2.5", "cuatro punto cinco": "4.5",
        "tres punto cinco": "3.5", "uno punto cinco": "1.5"
    }
    def convertir(valor):
        if pd.isna(valor):
            return np.nan
        if isinstance(valor, (int, float, np.number)):
            return float(valor)
        texto = str(valor).strip().lower()
        if texto in equivalencias:
            texto = equivalencias[texto]
        texto = texto.replace(",", ".")
        texto = re.sub(r"[^0-9eE.+-]", "", texto)
        if texto in ("", ".", "-", "+"):
            return np.nan
        try:
            return float(texto)
        except ValueError:
            return np.nan
    return serie.map(convertir)

def inferir_tipos(data):
    numericas, categoricas = [], []
    for col in data.columns:
        if pd.api.types.is_numeric_dtype(data[col]):
            numericas.append(col)
        else:
            convertida = convertir_numero_espanol(data[col])
            validos = data[col].notna().sum()
            proporcion = (convertida.notna().sum() / validos) if validos else 0
            if proporcion >= 0.80:
                numericas.append(col)
            else:
                categoricas.append(col)
    return numericas, categoricas

def resumen_calidad(data):
    return pd.DataFrame({
        "Columna": data.columns,
        "Tipo": [str(t) for t in data.dtypes],
        "No nulos": data.notna().sum().values,
        "Faltantes": data.isna().sum().values,
        "% faltantes": (data.isna().mean().values * 100).round(2),
        "Valores únicos": data.nunique(dropna=True).values
    })

def aplicar_imputacion(data, columnas, metodo_num, metodo_cat, constante_num, constante_cat):
    resultado = data.copy()
    for col in columnas:
        if resultado[col].isna().sum() == 0:
            continue
        if pd.api.types.is_numeric_dtype(resultado[col]):
            if metodo_num == "Media":
                valor = resultado[col].mean()
            elif metodo_num == "Mediana":
                valor = resultado[col].median()
            elif metodo_num == "Cero":
                valor = 0
            elif metodo_num == "Valor constante":
                valor = constante_num
            else:
