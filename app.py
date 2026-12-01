import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="EDA de datos de marcha",
    page_icon="🚶",
    layout="wide"
)

st.title("🚶 Exploración de datos de marcha")
st.markdown(
    """
    Dashboard de análisis exploratorio (EDA) con **datos sintéticos de marcha**.
    El conjunto contiene **1.000 muestras y 10 columnas**. Los datos se generan
    al ejecutar la aplicación y no corresponden a mediciones de una persona real.
    """
)

# -----------------------------
# Generación de datos sintéticos
# -----------------------------
@st.cache_data
def generar_datos(n_muestras=1000, semilla=42, nivel_ruido=1.0):
    rng = np.random.default_rng(semilla)

    # Tiempo y porcentaje normalizado del ciclo de marcha
    tiempo = np.arange(n_muestras) * 0.01
    ciclo_pct = np.linspace(0, 100, n_muestras, endpoint=False)

    # Señales cinemáticas sintéticas, con patrones periódicos aproximados.
    fase = 2 * np.pi * ciclo_pct / 100
    cadera = 20 + 25 * np.sin(fase - 0.5) + rng.normal(0, 2.0 * nivel_ruido, n_muestras)
    rodilla = 30 + 25 * np.sin(2 * fase - 1.0) + 12 * np.sin(fase) + rng.normal(0, 3.0 * nivel_ruido, n_muestras)
    tobillo = 5 + 12 * np.sin(fase + 0.8) + 5 * np.sin(2 * fase - 0.5) + rng.normal(0, 1.5 * nivel_ruido, n_muestras)

    # Variables espaciotemporales con variabilidad entre observaciones.
    velocidad = np.clip(rng.normal(1.05, 0.12, n_muestras), 0.55, 1.55)
    cadencia = np.clip(112 + 18 * (velocidad - 1.05) + rng.normal(0, 4, n_muestras), 75, 145)
    longitud_paso = np.clip(0.58 + 0.20 * (velocidad - 0.7) + rng.normal(0, 0.035, n_muestras), 0.35, 0.90)
    ancho_paso = np.clip(rng.normal(0.12, 0.025, n_muestras), 0.05, 0.22)
    simetria = np.clip(95 - 12 * np.abs(velocidad - 1.05) + rng.normal(0, 3, n_muestras), 70, 100)

    datos = pd.DataFrame({
        "tiempo_s": tiempo,
        "ciclo_marcha_pct": ciclo_pct,
        "cadera_flexion_deg": cadera,
        "rodilla_flexion_deg": rodilla,
        "tobillo_angulo_deg": tobillo,
        "velocidad_m_s": velocidad,
        "cadencia_pasos_min": cadencia,
        "longitud_paso_m": longitud_paso,
        "ancho_paso_m": ancho_paso,
        "simetria_marcha_pct": simetria
    })
    return datos


# -----------------------------
# Controles
# -----------------------------
with st.sidebar:
    st.header("Configuración")
    semilla = st.number_input("Semilla aleatoria", min_value=0, max_value=999999, value=42, step=1)
    ruido = st.slider("Nivel de ruido de las señales", min_value=0.3, max_value=2.5, value=1.0, step=0.1)
    st.caption("Cambia la semilla para generar otra realización de los datos.")
    st.info("El conjunto siempre contiene 1.000 filas y 10 columnas.")

df = generar_datos(1000, int(semilla), float(ruido))

# -----------------------------
# Resumen general
# -----------------------------
st.subheader("1. Vista general del conjunto de datos")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Número de muestras", f"{df.shape[0]:,}")
m2.metric("Número de variables", df.shape[1])
m3.metric("Valores faltantes", int(df.isna().sum().sum()))
m4.metric("Filas duplicadas", int(df.duplicated().sum()))

with st.expander("Descripción de las 10 variables"):
    descripciones = pd.DataFrame({
        "Variable": df.columns,
        "Descripción": [
            "Tiempo transcurrido (s)",
            "Progreso normalizado del ciclo de marcha (%)",
            "Ángulo de flexión/extensión de cadera (°)",
            "Ángulo de flexión de rodilla (°)",
            "Ángulo del tobillo (°)",
            "Velocidad de marcha (m/s)",
            "Cadencia (pasos/min)",
            "Longitud del paso (m)",
            "Ancho del paso (m)",
            "Índice sintético de simetría de marcha (%)"
        ]
    })
    st.dataframe(descripciones, use_container_width=True, hide_index=True)

st.dataframe(df.head(10), use_container_width=True)
st.download_button(
    "⬇️ Descargar datos en CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="datos_sinteticos_marcha_1000x10.csv",
    mime="text/csv"
)

# -----------------------------
# Estadística descriptiva
# -----------------------------
st.subheader("2. Estadística descriptiva")
st.dataframe(df.describe().T.round(3), use_container_width=True)

# -----------------------------
# Distribuciones
# -----------------------------
st.subheader("3. Distribución de las variables")
variables = df.columns.tolist()
variable_dist = st.selectbox("Selecciona una variable", variables, index=2)
fig_hist = px.histogram(
    df, x=variable_dist, nbins=35, marginal="box",
    title=f"Distribución de {variable_dist}",
    template="plotly_white"
)
fig_hist.update_layout(yaxis_title="Frecuencia", xaxis_title=variable_dist)
st.plotly_chart(fig_hist, use_container_width=True)

# -----------------------------
# Evolución de señales
# -----------------------------
st.subheader("4. Señales a lo largo del registro")
senal = st.multiselect(
    "Selecciona una o varias señales",
    ["cadera_flexion_deg", "rodilla_flexion_deg", "tobillo_angulo_deg"],
    default=["cadera_flexion_deg", "rodilla_flexion_deg", "tobillo_angulo_deg"]
)
if senal:
    fig_linea = px.line(
        df, x="tiempo_s", y=senal,
        title="Señales cinemáticas sintéticas",
        labels={"tiempo_s": "Tiempo (s)", "value": "Ángulo (°)", "variable": "Articulación"},
        template="plotly_white"
    )
    st.plotly_chart(fig_linea, use_container_width=True)
else:
    st.info("Selecciona al menos una señal para visualizarla.")

# -----------------------------
# Correlaciones
# -----------------------------
st.subheader("5. Matriz de correlación")
corr = df.corr(numeric_only=True)
fig_corr = px.imshow(
    corr, text_auto=".2f", aspect="auto",
    color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
    title="Correlación entre variables"
)
st.plotly_chart(fig_corr, use_container_width=True)

# -----------------------------
# Comparación de variables y valores atípicos
# -----------------------------
st.subheader("6. Diagramas de caja")
variables_box = st.multiselect(
    "Variables para comparar",
    variables,
    default=["cadera_flexion_deg", "rodilla_flexion_deg", "tobillo_angulo_deg"]
)
if variables_box:
    df_box = df[variables_box].melt(var_name="Variable", value_name="Valor")
    fig_box = px.box(
        df_box, x="Variable", y="Valor", points="outliers",
        title="Distribución y posibles valores atípicos",
        template="plotly_white"
    )
    st.plotly_chart(fig_box, use_container_width=True)
else:
    st.info("Selecciona al menos una variable.")

# -----------------------------
# Calidad de datos
# -----------------------------
st.subheader("7. Calidad de los datos")
calidad = pd.DataFrame({
    "Variable": df.columns,
    "Tipo de dato": [str(t) for t in df.dtypes],
    "Valores faltantes": df.isna().sum().values,
    "Valores únicos": df.nunique().values
})
st.dataframe(calidad, use_container_width=True, hide_index=True)

st.caption(
    "Nota: este dashboard es un ejercicio didáctico de EDA. "
    "Las relaciones y señales fueron simuladas y no deben interpretarse como "
    "resultados clínicos ni como patrones biomecánicos validados."
)
