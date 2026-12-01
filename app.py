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

    outlier_actions_list = [
        "Winsorizar (Limitar a umbrales)",
        "Reemplazar por Mediana",
        "Eliminar filas atípicas",
        "Solo detectar (no modificar)",
    ]
    outlier_action = st.selectbox(
        "Acción sobre atípicos:",
        options=outlier_actions_list,
        index=0,
    )

    st.divider()
    st.header("5. Asistente LLM y OCR (Groq / OpenAI)")
    llm_provider = st.selectbox("Proveedor LLM:", options=["Groq", "OpenAI"], index=0)
    api_key_input = st.text_input(
        f"API Key de {llm_provider}:",
        type="password",
        placeholder="gsk_..." if llm_provider == "Groq" else "sk-...",
        help="Se mantiene en memoria durante tu sesión y no se guarda en el código.",
    )
    groq_key_for_ocr = st.text_input(
        "API Key de Groq para OCR (si usas OpenAI arriba):",
        type="password",
        placeholder="gsk_...",
        help="Si ya seleccionaste Groq arriba, se usará esa misma API Key automáticamente.",
    )
    effective_groq_key = api_key_input.strip() if llm_provider == "Groq" else groq_key_for_ocr.strip()

    model_choices = GROQ_MODELS if llm_provider == "Groq" else OPENAI_MODELS
    selected_model_opt = st.selectbox("Modelo de análisis/chat:", options=model_choices, index=0)
    if selected_model_opt == "Personalizado...":
        llm_model = st.text_input(
            "ID de modelo personalizado:",
            value="openai/gpt-oss-120b" if llm_provider == "Groq" else "gpt-6.2-sol",
        )
    else:
        llm_model = selected_model_opt

    ocr_model_opt = st.selectbox("Modelo OCR (Groq Vision):", options=GROQ_OCR_MODELS, index=0)
    if ocr_model_opt == "Personalizado...":
        ocr_model = st.text_input(
            "ID de modelo OCR personalizado:",
            value="meta-llama/llama-4-scout-17b-16e-instruct",
        )
    else:
        ocr_model = ocr_model_opt

    llm_temp = st.slider("Temperatura (creatividad):", min_value=0.0, max_value=1.0, value=0.3, step=0.1)


# Ejecutar preproceso
df_clean, prep_logs, df_out_report = preprocess_biomech_df(
    df_raw=df_selected,
    ffill_terreno=ffill_terreno,
    strip_strings=strip_strings,
    drop_dups=drop_dups,
    impute_num_method=impute_num_method,
    impute_cat_method=impute_cat_method,
    outlier_cols=outlier_cols,
    outlier_method=outlier_method,
    iqr_factor=iqr_factor,
    z_threshold=z_threshold,
    outlier_action=outlier_action,
)

# Filtro por 'Variable' para análisis EDA/Tendencias
if "Variable" in df_clean.columns:
    var_options = ["Todas"] + sorted(df_clean["Variable"].dropna().astype(str).unique().tolist())
    var_filter = st.selectbox("Filtrar vista EDA/Tendencias por 'Variable':", options=var_options, index=0)
    df_viz = df_clean if var_filter == "Todas" else df_clean[df_clean["Variable"] == var_filter].copy()
else:
    var_filter = "Todas"
    df_viz = df_clean.copy()

# KPIs superiores
k1, k2, k3, k4 = st.columns(4)
k1.metric("Filas Originales", len(df_initial))
k2.metric("Filas Procesadas", len(df_clean), delta=len(df_clean) - len(df_initial))
k3.metric("Nulos Totales (Post)", int(df_clean.isna().sum().sum()))
k4.metric("Terrenos Únicos", int(df_clean["Terreno"].nunique()) if "Terreno" in df_clean.columns else 0)

eda_context_str = build_eda_context(
    df_initial=df_initial,
    df_clean=df_clean,
    df_viz=df_viz,
    prep_logs=prep_logs,
    df_out_report=df_out_report,
    var_filter=var_filter,
    ocr_context=st.session_state.ocr_context,
)

# Pestañas principales
tab_prep, tab_eda, tab_trends, tab_llm, tab_data = st.tabs(
    [
        "🧹 Preproceso y Atípicos",
        "📊 EDA y Distribuciones",
        "📈 Tendencias y Comparativas",
        "🤖 Hallazgos LLM y Chat EDA",
        "💾 Tabla Limpia y Descarga",
    ]
)

with tab_prep:
    st.subheader("Registro de Preproceso")
    for line in prep_logs:
        st.write(f"- {line}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Nulos Antes vs. Después")
        null_df = pd.DataFrame(
            {
                "Columna": df_selected.columns,
                "Nulos Originales": [int(df_selected[c].isna().sum()) for c in df_selected.columns],
                "Nulos Procesados": [int(df_clean[c].isna().sum()) if c in df_clean.columns else 0 for c in df_selected.columns],
            }
        )
        st.dataframe(null_df, use_container_width=True, hide_index=True)

    with c2:
        st.subheader("Resumen de Atípicos")
        if not df_out_report.empty:
            st.dataframe(df_out_report, use_container_width=True, hide_index=True)
        else:
            st.info("No se detectaron atípicos con los parámetros actuales.")

    num_clean_cols = [c for c in df_clean.columns if pd.api.types.is_numeric_dtype(df_clean[c])]
    if num_clean_cols:
        st.subheader("Comparación Antes vs. Después por Variable")
        col_cmp = st.selectbox("Variable a inspeccionar:", options=num_clean_cols, key="cmp_var")
        s_orig = to_float64_series(df_selected[col_cmp])
        s_proc = df_clean[col_cmp].astype("float64")
        cmp_df = pd.DataFrame(
            {
                "Valor": pd.concat([s_orig, s_proc], ignore_index=True),
                "Etapa": ["Original"] * len(s_orig) + ["Procesado"] * len(s_proc),
            }
        )
        fig_cmp = px.box(cmp_df, x="Etapa", y="Valor", color="Etapa", points="all", title=f"{col_cmp}: Original vs. Procesado")
        st.plotly_chart(fig_cmp, use_container_width=True)

with tab_eda:
    st.subheader("Estadísticas Descriptivas")
    num_viz_cols = [c for c in df_viz.columns if pd.api.types.is_numeric_dtype(df_viz[c])]
    cat_viz_cols = [c for c in CATEGORICAL_META_COLS if c in df_viz.columns]

    if num_viz_cols:
        st.dataframe(df_viz[num_viz_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(4), use_container_width=True)

    st.divider()
    st.subheader("Gráfico Exploratorio Configurable")
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        y_eda = st.selectbox("Variable numérica:", options=num_viz_cols, index=0)
    with e2:
        x_eda = st.selectbox("Eje X / Agrupación:", options=cat_viz_cols + ["Ninguna"], index=0)
    with e3:
        color_eda = st.selectbox("Color / Segmento:", options=["Ninguna"] + cat_viz_cols, index=2 if "Sujeto" in cat_viz_cols else 0)
    with e4:
        eda_chart = st.selectbox("Tipo de gráfica:", options=["Boxplot", "Violín", "Histograma", "Barras (Promedio)"])

    x_arg = None if x_eda == "Ninguna" else x_eda
    col_arg = None if color_eda == "Ninguna" else color_eda

    if eda_chart == "Boxplot":
        fig_e = px.box(df_viz, x=x_arg, y=y_eda, color=col_arg, points="all", title=f"Boxplot de {y_eda}")
    elif eda_chart == "Violín":
        fig_e = px.violin(df_viz, x=x_arg, y=y_eda, color=col_arg, box=True, points="all", title=f"Violín de {y_eda}")
    elif eda_chart == "Histograma":
        fig_e = px.histogram(df_viz, x=y_eda, color=col_arg, nbins=15, marginal="box", barmode="overlay", opacity=0.75, title=f"Histograma de {y_eda}")
    else:
        if x_arg:
            agg_df = df_viz.groupby([x_arg] + ([col_arg] if col_arg and col_arg != x_arg else []), as_index=False)[y_eda].mean()
            fig_e = px.bar(agg_df, x=x_arg, y=y_eda, color=col_arg if (col_arg and col_arg != x_arg) else None, barmode="group", title=f"Promedio de {y_eda} por {x_arg}")
        else:
            fig_e = px.histogram(df_viz, x=y_eda, title=f"Distribución de {y_eda}")

    st.plotly_chart(fig_e, use_container_width=True)

with tab_trends:
    st.subheader("Tendencias entre Condiciones de Terreno y Sujeto")
    num_viz_cols = [c for c in df_viz.columns if pd.api.types.is_numeric_dtype(df_viz[c])]
    cat_viz_cols = [c for c in CATEGORICAL_META_COLS if c in df_viz.columns]

    if "Terreno" in df_viz.columns and num_viz_cols:
        tr1, tr2, tr3 = st.columns(3)
        with tr1:
            metric_trend = st.selectbox("Métrica a analizar:", options=num_viz_cols, index=0)
        with tr2:
            seg_trend = st.selectbox("Comparar por:", options=["Ninguna"] + [c for c in cat_viz_cols if c != "Terreno"], index=1 if "Sujeto" in cat_viz_cols else 0)
        with tr3:
            agg_func = st.selectbox("Agregación:", options=["mean", "median", "max", "min"], index=0)

        group_cols = ["Terreno"] + ([seg_trend] if seg_trend != "Ninguna" else [])
        trend_df = df_viz.groupby(group_cols, as_index=False)[metric_trend].agg(agg_func)

        fig_tr = px.line(
            trend_df,
            x="Terreno",
            y=metric_trend,
            color=None if seg_trend == "Ninguna" else seg_trend,
            markers=True,
            title=f"Tendencia de {metric_trend} ({agg_func}) a lo largo de 'Terreno'",
        )
        st.plotly_chart(fig_tr, use_container_width=True)

    if len(num_viz_cols) >= 2:
        st.divider()
        st.subheader("Relación Bivariada y Línea de Tendencia")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            x_num = st.selectbox("Variable X:", options=num_viz_cols, index=0)
        with s2:
            y_num = st.selectbox("Variable Y:", options=num_viz_cols, index=min(1, len(num_viz_cols) - 1))
        with s3:
            c_num = st.selectbox("Agrupar color:", options=["Ninguna"] + cat_viz_cols, index=2 if "Sujeto" in cat_viz_cols else 0)
        with s4:
            t_mode = st.selectbox("Línea de tendencia:", options=["ols", "lowess", "Ninguna"], index=0)

        try:
            fig_sc = px.scatter(
                df_viz,
                x=x_num,
                y=y_num,
                color=None if c_num == "Ninguna" else c_num,
                trendline=None if t_mode == "Ninguna" else t_mode,
                hover_data=[c for c in ["Terreno", "Sujeto", "Variable"] if c in df_viz.columns],
                title=f"{y_num} vs. {x_num}",
            )
            st.plotly_chart(fig_sc, use_container_width=True)
        except Exception as e:
            st.warning(f"No se pudo trazar la línea de tendencia ({t_mode}): {e}")
            fig_sc = px.scatter(
                df_viz,
                x=x_num,
                y=y_num,
                color=None if c_num == "Ninguna" else c_num,
                hover_data=[c for c in ["Terreno", "Sujeto", "Variable"] if c in df_viz.columns],
                title=f"{y_num} vs. {x_num}",
            )
            st.plotly_chart(fig_sc, use_container_width=True)

        st.subheader("Matriz de Correlación")
        corr_type = st.selectbox("Método:", options=["pearson", "spearman", "kendall"], index=0)
        corr_mat = df_viz[num_viz_cols].corr(method=corr_type)
        fig_hm = px.imshow(corr_mat, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title=f"Correlación ({corr_type})")
        st.plotly_chart(fig_hm, use_container_width=True)

with tab_llm:
    st.subheader("OCR del Dashboard con Groq y Contexto Visual")
    st.caption(f"Modelo OCR configurado: **`{ocr_model}`** (API Groq)")

    ocr_img_file = st.file_uploader(
        "Sube o arrastra una captura del dashboard / gráfica para OCR",
        type=["png", "jpg", "jpeg", "webp"],
        key="ocr_dashboard_uploader",
    )
    if ocr_img_file is not None:
        st.image(ocr_img_file, caption="Imagen cargada para OCR", use_container_width=True)

    b_ocr1, b_ocr2 = st.columns([2, 1])
    with b_ocr1:
        ocr_btn = st.button(
            "🔍 Ejecutar OCR con Groq y Dar Contexto",
            type="secondary",
            use_container_width=True,
        )
    with b_ocr2:
        if st.button("🧹 Limpiar Contexto OCR", use_container_width=True):
            st.session_state.ocr_context = ""
            st.rerun()

    if ocr_btn:
        if ocr_img_file is None:
            st.warning("Primero sube o arrastra una imagen del dashboard.")
        elif not effective_groq_key:
            st.error("Ingresa una API Key de Groq en la barra lateral para ejecutar OCR.")
        else:
            with st.spinner("Extrayendo texto y contexto del dashboard con OCR de Groq..."):
                try:
                    mime = ocr_img_file.type or "image/png"
                    ocr_result = run_groq_ocr(
                        groq_api_key=effective_groq_key,
                        ocr_model=ocr_model,
                        image_bytes=ocr_img_file.getvalue(),
                        mime_type=mime,
                        temperature=0.1,
                    )
                    st.session_state.ocr_context = ocr_result
                    st.rerun()
                except Exception as e:
                    st.error(f"Error al ejecutar OCR en Groq: {e}")

    if st.session_state.ocr_context:
        st.markdown("### Contexto OCR Activo para el Dashboard")
        st.markdown(st.session_state.ocr_context)

    st.divider()
    st.subheader("Descripción Automática de Hallazgos con LLM")
    st.caption(f"Proveedor activo: **{llm_provider}** | Modelo: **`{llm_model}`**")

    col_gen, col_clear = st.columns([2, 1])
    with col_gen:
        gen_btn = st.button("✨ Describir Hallazgos del Preproceso y EDA", type="primary", use_container_width=True)
    with col_clear:
        if st.button("🗑️ Limpiar Chat", use_container_width=True):
            st.session_state.eda_chat_messages = []
            st.rerun()

    if gen_btn:
        if not api_key_input.strip():
            st.error(f"Por favor ingresa tu API Key de {llm_provider} en la barra lateral.")
        else:
            with st.spinner("Generando hallazgos clave a partir del EDA y contexto OCR..."):
                try:
                    system_prompt = (
                        "Eres un analista de datos y biomecánica. Analiza el contexto del preproceso, EDA "
                        "y cualquier contexto OCR del dashboard proporcionado, y redacta hallazgos claros, "
                        "precisos y accionables en español: "
                        "1) Calidad de datos y limpieza/atípicos, 2) Comparativa Jaipur vs. Prototipo, "
                        "3) Patrones entre Terrenos y métricas biomecánicas, 4) Correlaciones y contexto visual OCR. "
                        "Usa únicamente los datos entregados y no inventes cifras."
                    )
                    findings_resp = ask_llm(
                        provider=llm_provider,
                        api_key=api_key_input,
                        model=llm_model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": f"Contexto del EDA:\n\n{eda_context_str}"},
                        ],
                        temperature=llm_temp,
                    )
                    st.session_state.llm_findings = findings_resp
                except Exception as e:
                    st.error(f"Error al consultar el LLM ({llm_provider}): {e}")

    if st.session_state.llm_findings:
        st.markdown("### Hallazgos Generados")
        st.markdown(st.session_state.llm_findings)
    else:
        st.info("Haz clic en **'Describir Hallazgos del Preproceso y EDA'** para obtener un resumen analítico con tu LLM.")

    st.divider()
    st.subheader("Exportar Hallazgos, OCR y Conversación")
    export_content = format_findings_export(
        findings_text=st.session_state.llm_findings,
        ocr_text=st.session_state.ocr_context,
        chat_history=st.session_state.eda_chat_messages,
        provider=llm_provider,
        model=llm_model,
        var_filter=var_filter,
    )
    exp1, exp2 = st.columns(2)
    with exp1:
        st.download_button(
            label="📄 Exportar Hallazgos (.md)",
            data=export_content.encode("utf-8"),
            file_name="hallazgos_eda_llm.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with exp2:
        st.download_button(
            label="📝 Exportar Hallazgos (.txt)",
            data=export_content.encode("utf-8"),
            file_name="hallazgos_eda_llm.txt",
            mime="text/plain",
            use_container_width=True,
        )

    st.divider()
    st.subheader("Chat Interactivo sobre el EDA")
    for msg in st.session_state.eda_chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_question = st.chat_input("Pregunta sobre los promedios, desviaciones, terrenos, atípicos, OCR o correlaciones...")
    if user_question:
        if not api_key_input.strip():
            st.error(f"Ingresa tu API Key de {llm_provider} en la barra lateral para chatear.")
        else:
            st.session_state.eda_chat_messages.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Analizando tu pregunta sobre el EDA..."):
                    try:
                        chat_system = (
                            "Eres un asistente analítico especializado en el dataset biomecánico (Jaipur vs. Prototipo). "
                            "Responde en español basándote estrictamente en el contexto del EDA, el contexto OCR "
                            "del dashboard (si existe) y los hallazgos previos. Sé directo y cita las métricas exactas.\n\n"
                            f"--- CONTEXTO EDA Y OCR ACTUAL ---\n{eda_context_str}\n\n"
                            f"--- HALLAZGOS PREVIOS ---\n{st.session_state.llm_findings or 'Ninguno aún.'}"
                        )
                        api_messages = [{"role": "system", "content": chat_system}] + [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.eda_chat_messages[-10:]
                        ]
                        answer = ask_llm(
                            provider=llm_provider,
                            api_key=api_key_input,
                            model=llm_model,
                            messages=api_messages,
                            temperature=llm_temp,
                        )
                        st.markdown(answer)
                        st.session_state.eda_chat_messages.append({"role": "assistant", "content": answer})
                    except Exception as e:
                        err_msg = f"Error al obtener respuesta del LLM: {e}"
                        st.error(err_msg)

with tab_data:
    st.subheader("Dataset Procesado")
    st.dataframe(df_clean, use_container_width=True)

    csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar Dataset Limpio (CSV)",
        data=csv_bytes,
        file_name="jaipur_prototipo_procesado.csv",
        mime="text/csv",
    )
