import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA
# ---------------------------------------------------------
st.set_page_config(
    page_title="Preproceso y EDA - Biomecánica (Jaipur vs. Prototipo)",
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

    # 1. Limpieza de cadenas en columnas categóricas / texto
    if strip_strings:
        for col in df.columns:
            if col not in BIOMECH_NUMERIC_COLS and is_text_series(df[col]):
                s = df[col].astype("string").str.strip()
                s = s.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA, "null": pd.NA})
                df[col] = s
        logs.append("Espacios en blanco eliminados y cadenas vacías normalizadas a nulos.")

    # 2. Propagación hacia adelante (ffill) de 'Terreno' en bloques de registros
    if ffill_terreno and "Terreno" in df.columns:
        before_na = int(df["Terreno"].isna().sum())
        df["Terreno"] = df["Terreno"].ffill()
        after_na = int(df["Terreno"].isna().sum())
        logs.append(f"'Terreno' propagado hacia adelante (ffill): nulos {before_na} -> {after_na}.")

    # 3. Conversión explícita de métricas biomecánicas a float64
    for col in BIOMECH_NUMERIC_COLS:
        if col in df.columns:
            df[col] = to_float64_series(df[col])
    logs.append("Variables biomecánicas verificadas y convertidas a float64.")

    # 4. Eliminación de duplicados
    if drop_dups:
        dup_count = int(df.duplicated().sum())
        df = df.drop_duplicates()
        logs.append(f"Filas duplicadas exactas eliminadas: {dup_count}.")

    # 5. Imputación de valores faltantes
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

    # 6. Detección y ajuste de atípicos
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
            else:  # Z-Score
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


# ---------------------------------------------------------
# INTERFAZ PRINCIPAL Y BARRA LATERAL
# ---------------------------------------------------------
st.title("🦶 Plataforma de Preproceso, EDA y Tendencias: Jaipur vs. Prototipo")
st.markdown(
    "Carga un archivo **`.xlsx` o `.csv`** con la misma estructura de `Promedios y desv.std de Jaipur y prototipo.xlsx` "
    "mediante el botón o arrastrándolo sobre la plataforma. Ajusta columnas, imputación, umbrales de atípicos y visualizaciones."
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
            "Solo detectar (no modificar)",
        ],
        index=0,
    )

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

# Filtro opcional por 'Variable' (Promedio vs. Desv.Estand) para análisis EDA/Tendencias
st.sidebar.divider()
st.sidebar.header("5. Filtro de Análisis")
if "Variable" in df_clean.columns:
    var_options = ["Todas"] + sorted(df_clean["Variable"].dropna().astype(str).unique().tolist())
    var_filter = st.sidebar.selectbox("Filtrar por 'Variable':", options=var_options, index=0)
    df_viz = df_clean if var_filter == "Todas" else df_clean[df_clean["Variable"] == var_filter].copy()
else:
    df_viz = df_clean.copy()

# KPIs superiores
k1, k2, k3, k4 = st.columns(4)
k1.metric("Filas Originales", len(df_initial))
k2.metric("Filas Procesadas", len(df_clean), delta=len(df_clean) - len(df_initial))
k3.metric("Nulos Totales (Post)", int(df_clean.isna().sum().sum()))
k4.metric("Terrenos Únicos", int(df_clean["Terreno"].nunique()) if "Terreno" in df_clean.columns else 0)

# Pestañas principales
tab_prep, tab_eda, tab_trends, tab_data = st.tabs(
    [
        "🧹 Preproceso y Atípicos",
        "📊 EDA y Distribuciones",
        "📈 Tendencias y Comparativas",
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
