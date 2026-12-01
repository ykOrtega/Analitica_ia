import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA
# ---------------------------------------------------------
st.set_page_config(
    page_title="Plataforma de Preproceso y EDA - Rendimiento Académico",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXPECTED_COLUMNS = [
    "id_estudiante",
    "facultad",
    "horario_estudio",
    "participacion_clase",
    "asistencia_pct",
    "horas_biblioteca_virtual",
    "clics_material_extra",
    "uso_tutorias",
    "nota_corte1",
    "nota_corte2",
    "nota_final",
    "comentario_retro",
]

NUMERIC_COLS_BASE = [
    "asistencia_pct",
    "horas_biblioteca_virtual",
    "clics_material_extra",
    "nota_corte1",
    "nota_corte2",
    "nota_final",
]

CATEGORICAL_COLS_BASE = [
    "facultad",
    "horario_estudio",
    "participacion_clase",
    "uso_tutorias",
]

SPANISH_NUMBERS = {
    "cero": 0.0,
    "uno": 1.0,
    "un": 1.0,
    "dos": 2.0,
    "tres": 3.0,
    "cuatro": 4.0,
    "cinco": 5.0,
    "seis": 6.0,
    "siete": 7.0,
    "ocho": 8.0,
    "nueve": 9.0,
    "diez": 10.0,
}


def is_text_dtype(series: pd.Series) -> bool:
    """Detecta dtypes de texto clásicos (object) o de Arrow/String en pandas modernos."""
    dtype_str = str(series.dtype).lower()
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or "string" in dtype_str
        or "arrow" in dtype_str
    )


def parse_text_number(val) -> float:
    """Convierte valores numéricos o en texto en español (ej. 'Cuatro punto cinco') a float."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    try:
        if pd.isna(val):
            return np.nan
    except (TypeError, ValueError):
        pass

    if isinstance(val, (int, float, np.number)):
        return float(val)

    s = str(val).strip().lower().replace(",", ".")
    if s in ("", "nan", "none", "null", "na"):
        return np.nan

    try:
        return float(s)
    except ValueError:
        pass

    if "punto" in s:
        parts = [p.strip() for p in s.split("punto")]
        if len(parts) == 2 and parts[0] in SPANISH_NUMBERS and parts[1] in SPANISH_NUMBERS:
            return float(SPANISH_NUMBERS[parts[0]] + (SPANISH_NUMBERS[parts[1]] / 10.0))
    elif s in SPANISH_NUMBERS:
        return float(SPANISH_NUMBERS[s])

    return np.nan


def to_clean_float_series(series: pd.Series, parse_text: bool = True) -> pd.Series:
    """Convierte cualquier Serie (incluyendo dtypes Arrow/String) de forma segura a float64."""
    if parse_text and is_text_dtype(series):
        parsed = series.apply(parse_text_number)
        return pd.to_numeric(parsed, errors="coerce").astype("float64")
    return pd.to_numeric(series, errors="coerce").astype("float64")


def validate_schema(df: pd.DataFrame):
    """Verifica que el archivo cargado contenga las columnas esperadas."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    return len(missing) == 0, missing, extra


def preprocess_dataframe(
    df_raw: pd.DataFrame,
    parse_text_nums: bool,
    drop_duplicates: bool,
    strip_text: bool,
    impute_num_method: str,
    impute_cat_method: str,
    outlier_cols: list,
    outlier_method: str,
    iqr_factor: float,
    z_threshold: float,
    outlier_action: str,
    clip_academic_bounds: bool,
):
    """Ejecuta el pipeline completo de limpieza, imputación y tratamiento de atípicos."""
    df = df_raw.copy()
    logs = []

    # 1. Limpieza de cadenas de texto
    if strip_text:
        for col in df.columns:
            if is_text_dtype(df[col]) and col not in NUMERIC_COLS_BASE:
                s_clean = df[col].astype("string").str.strip()
                s_clean = s_clean.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NaN": pd.NA})
                df[col] = s_clean
        logs.append("Espacios en blanco eliminados en columnas de texto.")

    # 2. Conversión de columnas numéricas a float64
    for col in NUMERIC_COLS_BASE:
        if col in df.columns:
            before_na = int(df[col].isna().sum())
            df[col] = to_clean_float_series(df[col], parse_text=parse_text_nums)
            after_na = int(df[col].isna().sum())
            if parse_text_nums:
                logs.append(
                    f"Columna '{col}' convertida a float64 (nulos previos: {before_na}, nulos actuales: {after_na})."
                )

    # 3. Eliminación de duplicados
    if drop_duplicates:
        dup_rows = int(df.duplicated().sum())
        dup_ids = int(df["id_estudiante"].duplicated().sum()) if "id_estudiante" in df.columns else 0
        df = df.drop_duplicates()
        if "id_estudiante" in df.columns:
            df = df.drop_duplicates(subset=["id_estudiante"], keep="first")
        logs.append(
            f"Duplicados eliminados: {dup_rows} filas exactas y {dup_ids} IDs repetidos."
        )

    # 4. Imputación de valores faltantes
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [
        c
        for c in df.columns
        if c not in num_cols and c not in ["id_estudiante", "comentario_retro"]
    ]

    for col in num_cols:
        df[col] = df[col].astype("float64")
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            if impute_num_method == "Mediana":
                val = float(df[col].median())
                df[col] = df[col].fillna(val).astype("float64")
                logs.append(f"'{col}': {null_count} nulos imputados con Mediana ({val:.2f}).")
            elif impute_num_method == "Media":
                val = float(df[col].mean())
                df[col] = df[col].fillna(val).astype("float64")
                logs.append(f"'{col}': {null_count} nulos imputados con Media ({val:.2f}).")
            elif impute_num_method == "Cero (0)":
                df[col] = df[col].fillna(0.0).astype("float64")
                logs.append(f"'{col}': {null_count} nulos imputados con 0.")
            elif impute_num_method == "Eliminar filas con nulos":
                df = df.dropna(subset=[col])
                logs.append(f"'{col}': {null_count} filas con nulos eliminadas.")

    for col in cat_cols:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            non_null = df[col].dropna()
            if impute_cat_method == "Moda" and not non_null.empty:
                mode_val = non_null.mode().iloc[0]
                df[col] = df[col].fillna(mode_val)
                logs.append(f"'{col}': {null_count} nulos imputados con Moda ('{mode_val}').")
            else:
                df[col] = df[col].fillna("Desconocido")
                logs.append(f"'{col}': {null_count} nulos etiquetados como 'Desconocido'.")

    # 5. Restricción de dominio lógico (garantizando float64 antes de clip)
    if clip_academic_bounds:
        if "asistencia_pct" in df.columns:
            df["asistencia_pct"] = pd.to_numeric(df["asistencia_pct"], errors="coerce").astype("float64").clip(0.0, 100.0)
        for nota_col in ["nota_corte1", "nota_corte2", "nota_final"]:
            if nota_col in df.columns:
                df[nota_col] = pd.to_numeric(df[nota_col], errors="coerce").astype("float64").clip(0.0, 5.0)
        for pos_col in ["horas_biblioteca_virtual", "clics_material_extra"]:
            if pos_col in df.columns:
                df[pos_col] = pd.to_numeric(df[pos_col], errors="coerce").astype("float64").clip(lower=0.0)
        logs.append("Reglas de dominio aplicadas (notas [0-5], asistencia [0-100%], valores >= 0).")

    # 6. Detección y tratamiento de valores atípicos (Outliers)
    outlier_summary = []
    if outlier_method != "Ninguno" and outlier_cols:
        for col in outlier_cols:
            if col not in df.columns:
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            valid_series = df[col].dropna()
            if valid_series.empty:
                continue

            if outlier_method == "Rango Intercuartílico (IQR)":
                q1 = float(valid_series.quantile(0.25))
                q3 = float(valid_series.quantile(0.75))
                iqr = q3 - q1
                lower_bound = float(q1 - iqr_factor * iqr)
                upper_bound = float(q3 + iqr_factor * iqr)
            else:
                mean = float(valid_series.mean())
                std = float(valid_series.std())
                lower_bound = float(mean - z_threshold * std)
                upper_bound = float(mean + z_threshold * std)

            mask_outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
            n_out = int(mask_outliers.fillna(False).sum())

            if n_out > 0:
                if outlier_action == "Winsorizar (Limitar a umbrales)":
                    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound).astype("float64")
                    action_txt = f"Limitados a [{lower_bound:.2f}, {upper_bound:.2f}]"
                elif outlier_action == "Reemplazar por Mediana":
                    med = float(valid_series.median())
                    df.loc[mask_outliers.fillna(False), col] = med
                    df[col] = df[col].astype("float64")
                    action_txt = f"Reemplazados por mediana ({med:.2f})"
                elif outlier_action == "Eliminar filas atípicas":
                    df = df[~mask_outliers.fillna(False)]
                    action_txt = "Filas eliminadas"
                else:
                    action_txt = "Solo marcados (sin modificar)"

                outlier_summary.append(
                    {
                        "Columna": col,
                        "Atípicos Detectados": n_out,
                        "Límite Inferior": round(lower_bound, 2),
                        "Límite Superior": round(upper_bound, 2),
                        "Acción Aplicada": action_txt,
                    }
                )
                logs.append(f"Outliers en '{col}': {n_out} detectados -> {action_txt}.")

    return df, logs, pd.DataFrame(outlier_summary)


# ---------------------------------------------------------
# INTERFAZ PRINCIPAL Y BARRA LATERAL
# ---------------------------------------------------------
st.title("📊 Plataforma Interactiva de Preproceso, Limpieza y EDA")
st.markdown(
    "Carga tu archivo CSV con la estructura estándar (`experto.csv`), ajusta las reglas de limpieza, "
    "imputación y control de atípicos desde el panel lateral y explora las tendencias de forma dinámica."
)

with st.sidebar:
    st.header("1. Carga de Datos")
    uploaded_file = st.file_uploader(
        "Arrastra o selecciona un archivo CSV",
        type=["csv"],
        help="Debe mantener la estructura de columnas de experto.csv",
    )

    if uploaded_file is None:
        try:
            df_initial = pd.read_csv("experto.csv")
            st.success("Cargado automáticamente: `experto.csv`")
        except FileNotFoundError:
            st.warning("Por favor carga un archivo CSV para comenzar.")
            st.stop()
    else:
        try:
            df_initial = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Error al leer el archivo CSV: {e}")
            st.stop()

    is_valid, missing_cols, extra_cols = validate_schema(df_initial)
    if not is_valid:
        st.error(f"❌ Estructura inválida. Faltan columnas obligatorias: {', '.join(missing_cols)}")
        st.stop()
    if extra_cols:
        st.warning(f"⚠️ Columnas adicionales detectadas: {', '.join(extra_cols)}")

    st.divider()
    st.header("2. Selección de Columnas")
    selected_cols = st.multiselect(
        "Columnas activas para análisis:",
        options=list(df_initial.columns),
        default=list(df_initial.columns),
    )
    if not selected_cols:
        st.error("Debes seleccionar al menos una columna.")
        st.stop()

    df_working = df_initial[selected_cols].copy()

    st.divider()
    st.header("3. Limpieza e Imputación")
    parse_text_nums = st.checkbox(
        "Normalizar notas escritas en texto",
        value=True,
        help="Convierte valores como 'Cuatro punto cinco' o 'Tres' a formato numérico (4.5, 3.0).",
    )
    strip_text = st.checkbox("Limpiar espacios en blanco en textos", value=True)
    drop_duplicates = st.checkbox("Eliminar registros e IDs duplicados", value=True)
    clip_academic_bounds = st.checkbox(
        "Forzar rangos lógicos (Notas 0-5, Asistencia 0-100%)",
        value=True,
    )

    impute_num_method = st.selectbox(
        "Imputación de variables numéricas:",
        options=["Mediana", "Media", "Cero (0)", "Eliminar filas con nulos"],
        index=0,
    )
    impute_cat_method = st.selectbox(
        "Imputación de variables categóricas:",
        options=["Moda", "Etiqueta 'Desconocido'"],
        index=0,
    )

    st.divider()
    st.header("4. Ajuste de Valores Atípicos")
    available_num_cols = [c for c in NUMERIC_COLS_BASE if c in df_working.columns]
    outlier_cols = st.multiselect(
        "Columnas numéricas a evaluar:",
        options=available_num_cols,
        default=available_num_cols,
    )
    outlier_method = st.selectbox(
        "Método de detección:",
        options=["Rango Intercuartílico (IQR)", "Z-Score (Desviación Estándar)", "Ninguno"],
        index=0,
    )

    iqr_factor = 1.5
    z_threshold = 3.0
    if outlier_method == "Rango Intercuartílico (IQR)":
        iqr_factor = st.slider(
            "Umbral multiplicador IQR:",
            min_value=1.0,
            max_value=3.5,
            value=1.5,
            step=0.1,
        )
    elif outlier_method == "Z-Score (Desviación Estándar)":
        z_threshold = st.slider(
            "Umbral Z-Score (|Z| > umbral):",
            min_value=1.5,
            max_value=4.5,
            value=3.0,
            step=0.1,
        )

    outlier_action = st.selectbox(
        "Acción sobre atípicos detectados:",
        options=[
            "Winsorizar (Limitar a umbrales)",
            "Reemplazar por Mediana",
            "Eliminar filas atípicas",
            "Solo detectar (no modificar)",
        ],
        index=0,
    )

df_clean, process_logs, df_outliers_report = preprocess_dataframe(
    df_raw=df_working,
    parse_text_nums=parse_text_nums,
    drop_duplicates=drop_duplicates,
    strip_text=strip_text,
    impute_num_method=impute_num_method,
    impute_cat_method=impute_cat_method,
    outlier_cols=outlier_cols,
    outlier_method=outlier_method,
    iqr_factor=iqr_factor,
    z_threshold=z_threshold,
    outlier_action=outlier_action,
    clip_academic_bounds=clip_academic_bounds,
)

# ---------------------------------------------------------
# MÉTRICAS GLOBALES (KPIs)
# ---------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Registros Originales", len(df_initial))
col2.metric("Registros Procesados", len(df_clean), delta=len(df_clean) - len(df_initial))
col3.metric("Nulos Restantes", int(df_clean.isna().sum().sum()))
if "nota_final" in df_clean.columns:
    col4.metric("Promedio Nota Final", f"{df_clean['nota_final'].mean():.2f}")
if "asistencia_pct" in df_clean.columns:
    col5.metric("Asistencia Media", f"{df_clean['asistencia_pct'].mean():.1f}%")

# ---------------------------------------------------------
# PESTAÑAS DE NAVEGACIÓN
# ---------------------------------------------------------
tab_prep, tab_eda, tab_trends, tab_export = st.tabs(
    [
        "🧹 Preproceso y Auditoría",
        "📈 Análisis Exploratorio (EDA)",
        "🔍 Tendencias y Correlaciones",
        "💾 Datos y Descarga",
    ]
)

with tab_prep:
    st.subheader("Bitácora de Transformaciones Aplicadas")
    for log in process_logs:
        st.write(f"✅ {log}")

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Comparativa de Valores Nulos (Antes vs. Después)")
        nulls_comp = pd.DataFrame(
            {
                "Columna": df_working.columns,
                "Nulos Originales": [int(df_working[c].isna().sum()) for c in df_working.columns],
                "Nulos Tras Proceso": [int(df_clean[c].isna().sum()) if c in df_clean.columns else 0 for c in df_working.columns],
            }
        )
        st.dataframe(nulls_comp, use_container_width=True, hide_index=True)

    with c_right:
        st.subheader("Reporte de Valores Atípicos")
        if not df_outliers_report.empty:
            st.dataframe(df_outliers_report, use_container_width=True, hide_index=True)
        else:
            st.info("No se detectaron valores atípicos bajo los umbrales configurados.")

    st.subheader("Comparación Visual: Antes vs. Después del Ajuste de Atípicos")
    num_available = [c for c in df_clean.columns if pd.api.types.is_numeric_dtype(df_clean[c])]
    if num_available:
        col_box = st.selectbox(
            "Selecciona la variable numérica para comparar distribución:",
            options=num_available,
            key="box_compare_col",
        )
        raw_series = to_clean_float_series(df_working[col_box], parse_text=parse_text_nums)
        clean_series = df_clean[col_box].astype("float64")
        comp_df = pd.DataFrame(
            {
                "Valor": pd.concat([raw_series, clean_series], ignore_index=True),
                "Estado": ["Original"] * len(raw_series) + ["Procesado"] * len(clean_series),
            }
        )
        fig_comp = px.box(
            comp_df,
            x="Estado",
            y="Valor",
            color="Estado",
            points="all",
            title=f"Distribución y Atípicos en '{col_box}' (Original vs. Procesado)",
            color_discrete_sequence=["#EF553B", "#00CC96"],
        )
        st.plotly_chart(fig_comp, use_container_width=True)

with tab_eda:
    st.subheader("Estadísticas Descriptivas del Dataset Limpio")
    st.dataframe(df_clean.describe().T.round(3), use_container_width=True)

    st.divider()
    st.subheader("Configuración de Visualización Univariada y Agrupada")

    num_cols_clean = [c for c in df_clean.columns if pd.api.types.is_numeric_dtype(df_clean[c])]
    cat_cols_clean = [c for c in CATEGORICAL_COLS_BASE if c in df_clean.columns]

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    with ctrl1:
        eda_num_var = st.selectbox(
            "Variable Numérica:",
            options=num_cols_clean,
            index=len(num_cols_clean) - 1 if num_cols_clean else 0,
        )
    with ctrl2:
        eda_cat_var = st.selectbox(
            "Agrupar / Segmentar por:",
            options=["Ninguna"] + cat_cols_clean,
            index=1 if cat_cols_clean else 0,
        )
    with ctrl3:
        chart_type = st.selectbox(
            "Tipo de Gráfico:",
            options=["Histograma + KDE/Box", "Diagrama de Caja (Boxplot)", "Gráfico de Violín"],
        )
    with ctrl4:
        n_bins = st.slider("Número de intervalos (Bins):", min_value=5, max_value=50, value=20)

    color_arg = None if eda_cat_var == "Ninguna" else eda_cat_var

    if eda_num_var:
        if chart_type == "Histograma + KDE/Box":
            fig_eda = px.histogram(
                df_clean,
                x=eda_num_var,
                color=color_arg,
                nbins=n_bins,
                marginal="box",
                barmode="overlay",
                opacity=0.75,
                title=f"Distribución de {eda_num_var}" + (f" por {eda_cat_var}" if color_arg else ""),
            )
        elif chart_type == "Diagrama de Caja (Boxplot)":
            fig_eda = px.box(
                df_clean,
                x=color_arg,
                y=eda_num_var,
                color=color_arg,
                points="outliers",
                title=f"Boxplot de {eda_num_var}" + (f" por {eda_cat_var}" if color_arg else ""),
            )
        else:
            fig_eda = px.violin(
                df_clean,
                x=color_arg,
                y=eda_num_var,
                color=color_arg,
                box=True,
                points="all",
                title=f"Distribución de Violín de {eda_num_var}" + (f" por {eda_cat_var}" if color_arg else ""),
            )
        st.plotly_chart(fig_eda, use_container_width=True)

    if cat_cols_clean:
        st.subheader("Distribución de Variables Categóricas")
        cat_selected = st.selectbox("Selecciona categoría a inspeccionar:", options=cat_cols_clean, key="cat_freq_sel")
        freq_df = df_clean[cat_selected].value_counts(dropna=False).reset_index()
        freq_df.columns = [cat_selected, "Cantidad"]
        freq_df["Porcentaje (%)"] = (freq_df["Cantidad"] / max(len(df_clean), 1) * 100).round(2)

        c_bar, c_pie = st.columns(2)
        with c_bar:
            st.plotly_chart(
                px.bar(freq_df, x=cat_selected, y="Cantidad", color=cat_selected, text="Cantidad", title=f"Conteo por {cat_selected}"),
                use_container_width=True,
            )
        with c_pie:
            st.plotly_chart(
                px.pie(freq_df, names=cat_selected, values="Cantidad", hole=0.4, title=f"Proporción por {cat_selected}"),
                use_container_width=True,
            )

with tab_trends:
    st.subheader("Análisis de Tendencias y Relaciones entre Variables")
    num_cols_clean = [c for c in df_clean.columns if pd.api.types.is_numeric_dtype(df_clean[c])]
    cat_cols_clean = [c for c in CATEGORICAL_COLS_BASE if c in df_clean.columns]

    if len(num_cols_clean) >= 2:
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            x_axis = st.selectbox("Eje X (Variable Independiente):", options=num_cols_clean, index=0)
        with t2:
            y_axis = st.selectbox("Eje Y (Variable Objetivo):", options=num_cols_clean, index=len(num_cols_clean) - 1)
        with t3:
            color_trend = st.selectbox("Color por categoría:", options=["Ninguna"] + cat_cols_clean, index=1 if cat_cols_clean else 0)
        with t4:
            trendline_opt = st.selectbox("Línea de tendencia:", options=["ols", "lowess", "Ninguna"], index=0)

        try:
            fig_scatter = px.scatter(
                df_clean,
                x=x_axis,
                y=y_axis,
                color=None if color_trend == "Ninguna" else color_trend,
                trendline=None if trendline_opt == "Ninguna" else trendline_opt,
                hover_data=[c for c in ["id_estudiante", "facultad", "nota_final"] if c in df_clean.columns],
                title=f"Tendencia: {y_axis} vs. {x_axis}",
                opacity=0.8,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        except Exception as e:
            st.warning(f"No se pudo calcular la línea de tendencia ({trendline_opt}): {e}. Mostrando dispersión sin tendencia.")
            fig_scatter = px.scatter(
                df_clean,
                x=x_axis,
                y=y_axis,
                color=None if color_trend == "Ninguna" else color_trend,
                hover_data=[c for c in ["id_estudiante", "facultad", "nota_final"] if c in df_clean.columns],
                title=f"Dispersión: {y_axis} vs. {x_axis}",
                opacity=0.8,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        notas_presentes = [c for c in ["nota_corte1", "nota_corte2", "nota_final"] if c in df_clean.columns]
        if len(notas_presentes) >= 2:
            st.subheader("Evolución Promedio de Calificaciones por Corte")
            group_evol = st.selectbox(
                "Desglosar evolución de notas por:",
                options=cat_cols_clean if cat_cols_clean else ["General"],
            )
            if group_evol != "General":
                evol_df = df_clean.groupby(group_evol, as_index=False)[notas_presentes].mean()
                evol_long = evol_df.melt(
                    id_vars=group_evol,
                    value_vars=notas_presentes,
                    var_name="Evaluación",
                    value_name="Nota Promedio",
                )
                fig_line = px.line(
                    evol_long,
                    x="Evaluación",
                    y="Nota Promedio",
                    color=group_evol,
                    markers=True,
                    title=f"Trayectoria de Notas por {group_evol}",
                )
            else:
                means = df_clean[notas_presentes].mean().reset_index()
                means.columns = ["Evaluación", "Nota Promedio"]
                fig_line = px.line(means, x="Evaluación", y="Nota Promedio", markers=True, title="Trayectoria General de Notas")
            fig_line.update_yaxes(range=[0, 5.2])
            st.plotly_chart(fig_line, use_container_width=True)

        st.subheader("Mapa de Calor de Correlaciones")
        corr_method = st.selectbox("Método de correlación:", options=["pearson", "spearman", "kendall"], index=0)
        corr_matrix = df_clean[num_cols_clean].corr(method=corr_method)
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title=f"Matriz de Correlación ({corr_method.capitalize()})",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

with tab_export:
    st.subheader("Vista Previa del Dataset Procesado")
    st.dataframe(df_clean, use_container_width=True)

    csv_export = df_clean.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar Dataset Limpio (CSV)",
        data=csv_export,
        file_name="experto_procesado.csv",
        mime="text/csv",
    )
