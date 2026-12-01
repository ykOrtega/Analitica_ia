import base64
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
from openai import OpenAI
import streamlit as st

# ---------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA
# ---------------------------------------------------------
st.set_page_config(
    page_title="Preproceso, EDA y Asistente LLM - Biomecánica",
    page_icon="🦶",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXPECTED_COLUMNS = [
    "Terreno",
    "Sujeto",
    "Variable",
    "Rstride (s)",
    "Lstride (s)",
    "Rstance(s)",
    "Lstance (s)",
    "Rswing (s)",
    "Lswing (s)",
    "Rstance (%)",
    "Lstance (%)",
    "Rswing (%)",
    "Lswing (%)",
    "Rcadence",
    "Lcadence",
]

BIOMECH_NUMERIC_COLS = [
    "Rstride (s)",
    "Lstride (s)",
    "Rstance(s)",
    "Lstance (s)",
    "Rswing (s)",
    "Lswing (s)",
    "Rstance (%)",
    "Lstance (%)",
    "Rswing (%)",
    "Lswing (%)",
    "Rcadence",
    "Lcadence",
]

CATEGORICAL_META_COLS = ["Terreno", "Sujeto", "Variable"]

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "Personalizado...",
]

GROQ_OCR_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "Personalizado...",
]

OPENAI_MODELS = [
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6.1-terra",
    "gpt-6-luna",
    "Personalizado...",
]


def is_text_series(series: pd.Series) -> bool:
    """Detecta series de texto (object, string o Arrow string)."""
    dtype_str = str(series.dtype).lower()
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or "string" in dtype_str
        or "arrow" in dtype_str
    )


def to_float64_series(series: pd.Series) -> pd.Series:
    """Convierte de forma segura cualquier serie a float64."""
    if is_text_series(series):
        cleaned = series.astype("string").str.strip().str.replace(",", ".", regex=False)
        return pd.to_numeric(cleaned, errors="coerce").astype("float64")
    return pd.to_numeric(series, errors="coerce").astype("float64")


@st.cache_data
def load_spreadsheet(file_or_path, sheet_name=None):
    """Carga un archivo Excel (.xlsx/.xls) o CSV y devuelve las hojas disponibles."""
    if isinstance(file_or_path, str):
        if file_or_path.lower().endswith(".csv"):
            df = pd.read_csv(file_or_path)
            return df, ["CSV"]
        xls = pd.ExcelFile(file_or_path, engine="openpyxl")
        sheets = xls.sheet_names
        target_sheet = sheet_name if sheet_name in sheets else sheets[0]
        df = pd.read_excel(file_or_path, sheet_name=target_sheet, engine="openpyxl")
        return df, sheets
    else:
        name = file_or_path.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(file_or_path)
            return df, ["CSV"]
        xls = pd.ExcelFile(file_or_path, engine="openpyxl")
        sheets = xls.sheet_names
        target_sheet = sheet_name if sheet_name in sheets else sheets[0]
        df = pd.read_excel(file_or_path, sheet_name=target_sheet, engine="openpyxl")
        return df, sheets


def validate_columns(df: pd.DataFrame):
    """Comprueba columnas faltantes o adicionales respecto a la estructura esperada."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    return len(missing) == 0, missing, extra


def preprocess_biomech_df(
    df_raw: pd.DataFrame,
    ffill_terreno: bool,
    strip_strings: bool,
    drop_dups: bool,
    impute_num_method: str,
    impute_cat_method: str,
    outlier_cols: list,
    outlier_method: str,
    iqr_factor: float,
    z_threshold: float,
    outlier_action: str,
):
    """Ejecuta limpieza, imputación y tratamiento de atípicos."""
    df = df_raw.copy()
    logs = []

    if strip_strings:
        for col in df.columns:
            if col not in BIOMECH_NUMERIC_COLS and is_text_series(df[col]):
                s = df[col].astype("string").str.strip()
                s = s.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA, "null": pd.NA})
                df[col] = s
        logs.append("Espacios en blanco eliminados y cadenas vacías normalizadas a nulos.")

    if ffill_terreno and "Terreno" in df.columns:
        before_na = int(df["Terreno"].isna().sum())
        df["Terreno"] = df["Terreno"].ffill()
        after_na = int(df["Terreno"].isna().sum())
        logs.append(f"'Terreno' propagado hacia adelante (ffill): nulos {before_na} -> {after_na}.")

    for col in BIOMECH_NUMERIC_COLS:
        if col in df.columns:
            df[col] = to_float64_series(df[col])
    logs.append("Variables biomecánicas verificadas y convertidas a float64.")

    if drop_dups:
        dup_count = int(df.duplicated().sum())
        df = df.drop_duplicates()
        logs.append(f"Filas duplicadas exactas eliminadas: {dup_count}.")

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in num_cols]

    for col in num_cols:
        df[col] = df[col].astype("float64")
        n_na = int(df[col].isna().sum())
        if n_na > 0:
            if impute_num_method == "Mediana":
                val = float(df[col].median())
                df[col] = df[col].fillna(val).astype("float64")
                logs.append(f"'{col}': {n_na} nulos imputados con Mediana ({val:.4f}).")
            elif impute_num_method == "Media":
                val = float(df[col].mean())
                df[col] = df[col].fillna(val).astype("float64")
                logs.append(f"'{col}': {n_na} nulos imputados con Media ({val:.4f}).")
            elif impute_num_method == "Cero (0)":
                df[col] = df[col].fillna(0.0).astype("float64")
                logs.append(f"'{col}': {n_na} nulos imputados con 0.")
            elif impute_num_method == "Eliminar filas":
                df = df.dropna(subset=[col])
                logs.append(f"'{col}': {n_na} filas con nulos eliminadas.")

    for col in cat_cols:
        n_na = int(df[col].isna().sum())
        if n_na > 0:
            non_null = df[col].dropna()
            if impute_cat_method == "Moda" and not non_null.empty:
                mode_val = non_null.mode().iloc[0]
                df[col] = df[col].fillna(mode_val)
                logs.append(f"'{col}': {n_na} nulos imputados con Moda ('{mode_val}').")
            else:
                df[col] = df[col].fillna("Sin_Dato")
                logs.append(f"'{col}': {n_na} nulos imputados con 'Sin_Dato'.")

    outlier_records = []
    if outlier_method != "Ninguno" and outlier_cols:
        for col in outlier_cols:
            if col not in df.columns:
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            s_valid = df[col].dropna()
            if s_valid.empty:
                continue

            if outlier_method == "Rango Intercuartílico (IQR)":
                q1 = float(s_valid.quantile(0.25))
                q3 = float(s_valid.quantile(0.75))
                iqr = q3 - q1
                low = float(q1 - iqr_factor * iqr)
                high = float(q3 + iqr_factor * iqr)
            else:
                mu = float(s_valid.mean())
                sd = float(s_valid.std())
                low = float(mu - z_threshold * sd)
                high = float(mu + z_threshold * sd)

            mask = ((df[col] < low) | (df[col] > high)).fillna(False)
            n_out = int(mask.sum())

            if n_out > 0:
                if outlier_action == "Winsorizar (Limitar a umbrales)":
                    df[col] = df[col].clip(lower=low, upper=high).astype("float64")
                    action_desc = f"Limitados a [{low:.4f}, {high:.4f}]"
                elif outlier_action == "Reemplazar por Mediana":
                    med = float(s_valid.median())
                    df.loc[mask, col] = med
                    df[col] = df[col].astype("float64")
                    action_desc = f"Reemplazados por mediana ({med:.4f})"
                elif outlier_action == "Eliminar filas atípicas":
                    df = df[~mask]
                    action_desc = "Filas eliminadas"
                else:
                    action_desc = "Solo detectados (sin modificar)"

                outlier_records.append(
                    {
                        "Variable": col,
                        "Atípicos": n_out,
                        "Umbral Inferior": round(low, 4),
                        "Umbral Superior": round(high, 4),
                        "Acción": action_desc,
                    }
                )
                logs.append(f"Atípicos en '{col}': {n_out} -> {action_desc}.")

    return df, logs, pd.DataFrame(outlier_records)


def build_eda_context(
    df_initial: pd.DataFrame,
    df_clean: pd.DataFrame,
    df_viz: pd.DataFrame,
    prep_logs: list,
    df_out_report: pd.DataFrame,
    var_filter: str,
    ocr_context: str = "",
) -> str:
    """Construye un resumen estructurado y conciso del EDA actual para el LLM."""
    num_cols = [c for c in df_viz.columns if pd.api.types.is_numeric_dtype(df_viz[c])]
    parts = [
        f"Filas originales: {len(df_initial)} | Filas tras preproceso: {len(df_clean)} | Filas en vista EDA: {len(df_viz)}",
        f"Filtro activo en 'Variable': {var_filter}",
        "Pasos de preproceso:\n- " + "\n- ".join(prep_logs if prep_logs else ["Sin cambios"]),
    ]

    if not df_out_report.empty:
        parts.append("Resumen de atípicos:\n" + df_out_report.to_string(index=False))
    else:
        parts.append("Resumen de atípicos: Ninguno detectado con los umbrales actuales.")

    if num_cols:
        desc = df_viz[num_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(4)
        parts.append("Estadísticas descriptivas (vista EDA):\n" + desc.to_string())

        if "Sujeto" in df_viz.columns:
            by_subj = df_viz.groupby("Sujeto", dropna=False)[num_cols[:6]].mean().round(4)
            parts.append("Promedio por Sujeto (primeras 6 métricas):\n" + by_subj.to_string())

        if "Terreno" in df_viz.columns and len(num_cols) >= 2:
            by_terr = df_viz.groupby("Terreno", dropna=False)[num_cols[:4]].mean().round(4)
            parts.append("Promedio por Terreno (primeras 4 métricas):\n" + by_terr.to_string())

        corr = df_viz[num_cols].corr(numeric_only=True)
        pairs = []
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                val = corr.iloc[i, j]
                if pd.notna(val):
                    pairs.append((abs(val), float(val), num_cols[i], num_cols[j]))
        pairs.sort(reverse=True)
        if pairs:
            top_corr = [f"{a} vs {b}: r={r:.3f}" for _, r, a, b in pairs[:6]]
            parts.append("Correlaciones más fuertes:\n- " + "\n- ".join(top_corr))

    if ocr_context and ocr_context.strip():
        parts.append("Contexto adicional extraído por OCR del dashboard:\n" + ocr_context.strip())

    return "\n\n".join(parts)


def get_llm_client(provider: str, api_key: str) -> OpenAI:
    """Crea un cliente OpenAI apuntando a Groq o a OpenAI según el proveedor elegido."""
    clean_key = api_key.strip()
    if provider == "Groq":
        return OpenAI(api_key=clean_key, base_url="https://api.groq.com/openai/v1")
    return OpenAI(api_key=clean_key)


def ask_llm(
    provider: str,
    api_key: str,
    model: str,
    messages: list,
    temperature: float = 0.3,
) -> str:
    """Envía mensajes al chat completion del proveedor seleccionado."""
    client = get_llm_client(provider, api_key)
    temp_val = max(0.01, float(temperature)) if provider == "Groq" else float(temperature)
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temp_val,
    )
    return resp.choices[0].message.content


def run_groq_ocr(
    groq_api_key: str,
    ocr_model: str,
    image_bytes: bytes,
    mime_type: str,
    temperature: float = 0.1,
) -> str:
    """Ejecuta OCR y extracción de contexto visual sobre una imagen usando la API de Groq."""
    client = OpenAI(api_key=groq_api_key.strip(), base_url="https://api.groq.com/openai/v1")
    b64_data = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64_data}"

    prompt_text = (
        "Realiza OCR detallado de esta imagen de dashboard/gráfica y entrega en español:\n"
        "1. Texto, títulos, etiquetas de ejes, leyendas y valores numéricos visibles.\n"
        "2. Contexto visual relevante del dashboard (comparativas, tendencias, picos o categorías mostradas).\n"
        "No inventes datos que no sean legibles en la imagen."
    )
    temp_val = max(0.01, float(temperature))
    resp = client.chat.completions.create(
        model=ocr_model,
        temperature=temp_val,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    )
    return resp.choices[0].message.content


def format_findings_export(
    findings_text: str,
    ocr_text: str,
    chat_history: list,
    provider: str,
    model: str,
    var_filter: str,
) -> str:
    """Genera un documento Markdown consolidado con OCR, hallazgos y conversación del EDA."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Reporte de Hallazgos y Análisis EDA (Jaipur vs. Prototipo)",
        f"- **Fecha de generación:** {stamp}",
        f"- **Proveedor LLM:** {provider}",
        f"- **Modelo:** {model}",
        f"- **Filtro 'Variable' activo:** {var_filter}",
        "",
        "## Contexto OCR del Dashboard (Groq)",
        ocr_text if ocr_text else "_Sin contexto OCR registrado._",
        "",
        "## Hallazgos Generados por el LLM",
        findings_text if findings_text else "_Aún no se han generado hallazgos._",
        "",
        "## Historial de Chat sobre el EDA",
    ]
    if chat_history:
        for msg in chat_history:
            role_label = "Usuario" if msg["role"] == "user" else "Asistente LLM"
            lines.append(f"### {role_label}\n{msg['content']}\n")
    else:
        lines.append("_Sin preguntas registradas en el chat._\n")
    return "\n".join(lines)


# ---------------------------------------------------------
# ESTADO DE SESIÓN PARA HALLAZGOS, OCR Y CHAT
# ---------------------------------------------------------
if "llm_findings" not in st.session_state:
    st.session_state.llm_findings = ""
if "ocr_context" not in st.session_state:
    st.session_state.ocr_context = ""
if "eda_chat_messages" not in st.session_state:
    st.session_state.eda_chat_messages = []


# ---------------------------------------------------------
# INTERFAZ PRINCIPAL Y BARRA LATERAL
# ---------------------------------------------------------
st.title("🦶 Plataforma de Preproceso, EDA y Asistente LLM: Jaipur vs. Prototipo")
st.markdown(
    "Carga un archivo **`.xlsx` o `.csv`** con la misma estructura de `Promedios y desv.std de Jaipur y prototipo.xlsx` "
    "mediante el botón o arrastrándolo sobre la plataforma, configura el preproceso y analiza los hallazgos con un LLM."
)

default_file = "Promedios y desv.std de Jaipur y prototipo.xlsx"

with st.sidebar:
    st.header("1. Carga de Archivo")
    uploaded_file = st.file_uploader(
        "Arrastra o selecciona un archivo (.xlsx, .xls, .csv)",
        type=["xlsx", "xls", "csv"],
    )

    selected_sheet = None
    if uploaded_file is None:
        try:
            df_initial, sheets = load_spreadsheet(default_file)
            if len(sheets) > 1:
                selected_sheet = st.selectbox("Hoja de cálculo:", options=sheets, index=0)
                df_initial, _ = load_spreadsheet(default_file, sheet_name=selected_sheet)
            st.success(f"Archivo por defecto cargado: `{default_file}`")
        except FileNotFoundError:
            st.warning("Arrastra o selecciona un archivo para comenzar.")
            st.stop()
        except Exception as e:
            st.error(f"Error al cargar el archivo por defecto: {e}")
            st.stop()
    else:
        try:
            _, sheets = load_spreadsheet(uploaded_file)
            if len(sheets) > 1:
                selected_sheet = st.selectbox("Selecciona la hoja:", options=sheets, index=0)
            df_initial, _ = load_spreadsheet(uploaded_file, sheet_name=selected_sheet)
        except Exception as e:
            st.error(f"Error al leer el archivo subido: {e}")
            st.stop()

    is_valid, missing_cols, extra_cols = validate_columns(df_initial)
    if not is_valid:
        st.warning(f"Faltan columnas esperadas: {', '.join(missing_cols)}")
    if extra_cols:
        st.info(f"Columnas adicionales detectadas: {', '.join(extra_cols)}")

    st.divider()
    st.header("2. Selección de Columnas")
    active_cols = st.multiselect(
        "Columnas activas:",
        options=list(df_initial.columns),
        default=list(df_initial.columns),
    )
    if not active_cols:
        st.error("Selecciona al menos una columna.")
        st.stop()

    df_selected = df_initial[active_cols].copy()

    st.divider()
    st.header("3. Limpieza e Imputación")
    ffill_terreno = st.checkbox(
        "Rellenar 'Terreno' hacia adelante (ffill)",
        value=True,
        help="Propaga el nombre del terreno a las filas agrupadas donde aparece vacío.",
    )
    strip_strings = st.checkbox("Limpiar espacios en textos (ej. 'Prototipo ')", value=True)
    drop_dups = st.checkbox("Eliminar filas duplicadas", value=True)

    impute_num_method = st.selectbox(
        "Imputación numérica:",
        options=["Mediana", "Media", "Cero (0)", "Eliminar filas"],
        index=0,
    )
    impute_cat_method = st.selectbox(
        "Imputación categórica:",
        options=["Moda", "Sin_Dato"],
        index=0,
    )

    st.divider()
    st.header("4. Ajuste de Atípicos")
    avail_num_for_out = [c for c in BIOMECH_NUMERIC_COLS if c in df_selected.columns]
    outlier_cols = st.multiselect(
        "Variables numéricas a evaluar:",
        options=avail_num_for_out,
        default=avail_num_for_out,
    )
    outlier_method = st.selectbox(
        "Método de detección:",
        options=["Rango Intercuartílico (IQR)", "Z-Score (Desviación Estándar)", "Ninguno"],
        index=0,
    )

    iqr_factor = 1.5
    z_threshold = 3.0
    if outlier_method == "Rango Intercuartílico (IQR)":
        iqr_factor = st.slider("Multiplicador IQR:", min_value=1.0, max_value=3.5, value=1.5, step=0.1)
    elif outlier_method == "Z-Score (Desviación Estándar)":
        z_threshold = st.slider("Umbral |Z-Score|:", min_value=1.5, max_value=4.5, value=3.0, step=0.1)

    outlier_action = st.selectbox(
        "Acción sobre atípicos:",
        options=[
            "Winsorizar (Limitar a umbrales)",
            "Reemplazar por Mediana",
            "Eliminar filas atípicas",
            "Solo
