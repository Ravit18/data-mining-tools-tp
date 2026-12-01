"""Aplicación Streamlit: priorización de clientes para la campaña de depósitos a plazo.

Ejecutar localmente desde la raíz del proyecto:
    streamlit run streamlit_app.py
"""
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # el pipeline guardado referencia funciones de src.features

from src import config, data, explain  # noqa: E402

JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed"]
ETIQUETAS_JOB = {
    "admin.": "Administrativo", "blue-collar": "Obrero", "entrepreneur": "Emprendedor",
    "housemaid": "Trabajador/a del hogar", "management": "Gerencia", "retired": "Jubilado/a",
    "self-employed": "Independiente", "services": "Servicios", "student": "Estudiante",
    "technician": "Técnico", "unemployed": "Desempleado/a",
}
NUMERICAS = ["age", "balance", "campaign", "pdays", "previous"]
ETIQUETAS_VARIABLE = {
    "age": "Edad", "balance": "Saldo", "campaign": "Llamadas en esta campaña", "previous": "Contactos anteriores",
    "pdays": "Días desde el último contacto", "contactado_antes": "Contactado antes", "job": "Ocupación",
    "marital": "Estado civil", "education": "Educación", "contact": "Medio de contacto",
    "poutcome": "Resultado anterior", "default": "Mora", "housing": "Hipoteca", "loan": "Préstamo personal",
}
DESCONOCIDO = "(desconocido)"

st.set_page_config(page_title="Priorización de llamadas", page_icon="📞", layout="wide")


@st.cache_resource
def cargar_modelo():
    return joblib.load(config.FINAL_MODEL)


@st.cache_data
def clientes_ejemplo():
    """200 clientes posteriores al corte temporal: el modelo no los vio y no son de la prueba final."""
    train, val, _ = data.train_val_test_split(data.clean(data.load_raw()))
    recientes = pd.concat([train, val]).query("orden >= @config.TEMPORAL_CUTOFF")
    return recientes.sample(200, random_state=config.SEED).drop(columns=["y", "orden", "duration", "month", "day"])


def percentil(score):
    ref = art["puntajes_referencia"]
    return np.searchsorted(ref, score, side="right") / len(ref) * 100


def preparar_entrada(df, columnas):
    """Valida un CSV con el formato del proyecto o el original de UCI."""
    if df.empty:
        raise ValueError("El archivo no tiene clientes.")
    df = df.replace({"unknown": np.nan, "": np.nan})
    faltan = [c for c in columnas if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas: {', '.join(faltan)}")
    df = df[columnas].copy()
    for col in NUMERICAS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    invalidas = [c for c in NUMERICAS if df[c].isna().any()]
    if invalidas:
        raise ValueError(f"Hay valores vacíos o no numéricos en: {', '.join(invalidas)}")
    return df


art = cargar_modelo()
pipeline, columnas, capacidad = art["pipeline"], art["columnas_entrada"], art["capacidad"]

st.title("Priorización de clientes para depósitos a plazo")
st.caption(
    "Proyecto integrador – Data Mining Tools (CC209), UPC. "
    f"Modelo: {art['modelo']} entrenado con el dataset Bank Marketing (UCI). "
    "Usa solo información disponible antes de llamar."
)
st.warning(
    "**Demostración académica; no usar para decidir llamadas reales.** En la prueba final, el modelo captó "
    "34.7 % de los suscriptores en el top 20 % y la regla de negocio, 35.8 %: no demostró ser mejor."
)

tab_cliente, tab_lista, tab_info = st.tabs(["Evaluar un cliente", "Priorizar una lista (CSV)", "Sobre el modelo"])

# --- Un cliente -------------------------------------------------------------------------
with tab_cliente:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Perfil")
        age = st.number_input("Edad", 18, 100, 40)
        job = st.selectbox("Ocupación", [DESCONOCIDO] + JOBS, index=5,
                           format_func=lambda j: ETIQUETAS_JOB.get(j, j))
        marital = st.selectbox("Estado civil", ["married", "single", "divorced"],
                               format_func={"married": "Casado/a", "single": "Soltero/a",
                                            "divorced": "Divorciado/a o viudo/a"}.get)
        education = st.selectbox("Educación", ["secondary", "tertiary", "primary", DESCONOCIDO],
                                 format_func=lambda e: {"secondary": "Secundaria", "tertiary": "Superior",
                                                        "primary": "Primaria"}.get(e, e))
    with c2:
        st.subheader("Situación financiera")
        balance = st.number_input("Saldo promedio anual (€)", -10000, 200000, 500, step=100)
        housing = st.radio("¿Préstamo hipotecario?", ["no", "yes"], horizontal=True,
                           format_func={"no": "No", "yes": "Sí"}.get)
        loan = st.radio("¿Préstamo personal?", ["no", "yes"], horizontal=True,
                        format_func={"no": "No", "yes": "Sí"}.get)
        default = st.radio("¿Crédito en mora?", ["no", "yes"], horizontal=True,
                           format_func={"no": "No", "yes": "Sí"}.get)
    with c3:
        st.subheader("Campaña")
        contact = st.selectbox("Medio de contacto", ["cellular", "telephone", DESCONOCIDO],
                               format_func=lambda c: {"cellular": "Celular", "telephone": "Teléfono fijo"}.get(c, c))
        campaign = st.number_input("Llamadas en esta campaña (incluida esta)", 1, 70, 1)
        contactado = st.checkbox("Fue contactado en una campaña anterior")
        pdays = st.number_input("Días desde el último contacto anterior", 0, 999, 180, disabled=not contactado)
        previous = st.number_input("Contactos en campañas anteriores", 1, 300, 1, disabled=not contactado)
        poutcome = st.selectbox("Resultado de la campaña anterior", ["failure", "success", "other", DESCONOCIDO],
                                disabled=not contactado,
                                format_func=lambda p: {"failure": "No aceptó", "success": "Aceptó",
                                                       "other": "Otro"}.get(p, p))

    st.divider()

    def nulo(v):
        return np.nan if v == DESCONOCIDO else v

    cliente = pd.DataFrame([{
        "age": age, "job": nulo(job), "marital": marital, "education": nulo(education),
        "default": default, "balance": balance, "housing": housing, "loan": loan,
        "contact": nulo(contact), "campaign": campaign,
        "pdays": pdays if contactado else -1, "previous": previous if contactado else 0,
        "poutcome": nulo(poutcome) if contactado else np.nan,
    }])[columnas]
    score = float(pipeline.predict_proba(cliente)[:, 1][0])
    pct = percentil(score)

    m1, m2 = st.columns(2)
    m1.metric("Puntaje del modelo", f"{score:.3f}")
    m2.metric("Posición de referencia", f"Top {max(1, 100 - pct):.0f} %",
              help="Comparado con clientes de febrero a mayo de 2009, puntuados por modelos que no los usaron para entrenar.")
    if pct >= 100 * (1 - capacidad):
        st.success("**Prioridad alta.** Su puntaje está en el 20 % superior de la referencia.")
    else:
        st.info("**Prioridad baja.** Su puntaje no está en el 20 % superior de la referencia.")
    st.caption("El puntaje sirve para ordenar clientes; no es una probabilidad calibrada. "
               "Para decidir a quién llamar dentro de una campaña, usa la pestaña de lista.")

    st.subheader("¿Qué influyó en este puntaje?")
    aportes = explain.contribuciones(pipeline, cliente).iloc[0]
    aportes = aportes.loc[aportes.abs().nlargest(6).index].rename(ETIQUETAS_VARIABLE)
    st.bar_chart(aportes.rename("Aporte al puntaje"), horizontal=True, sort=False, height=260,
                 x_label="", y_label="Aporte al puntaje")
    st.caption("Valores SHAP de las 6 variables con mayor aporte. Positivo: sube el puntaje; negativo: lo baja. "
               "Explican el cálculo del modelo, no las causas de que alguien suscriba.")

# --- Lista CSV --------------------------------------------------------------------------
with tab_lista:
    st.write(
        "Sube un CSV con una fila por cliente. Columnas requeridas: "
        + ", ".join(f"`{c}`" for c in columnas)
        + ". También se acepta el formato original de UCI, separado por comas o punto y coma. "
          "El modelo no usa `duration`, `y` ni las columnas de fecha. "
          "Se recomienda llamar al **20 % con mayor puntaje de la lista**."
    )
    archivo = st.file_uploader("Archivo CSV", type="csv")
    usar_ejemplo = st.toggle("Usar 200 clientes de ejemplo (no usados para entrenar)")

    lista = None
    if archivo is not None:
        try:
            lista = pd.read_csv(archivo, sep=None, engine="python")
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, csv.Error):
            st.error("No se pudo leer el archivo. Comprueba que sea un CSV en UTF-8.")
    elif usar_ejemplo:
        lista = clientes_ejemplo()

    if lista is not None:
        try:
            X = preparar_entrada(lista, columnas)
        except ValueError as e:
            st.error(str(e))
        else:
            resultado = lista.copy()
            resultado["puntaje"] = pipeline.predict_proba(X)[:, 1]
            resultado = resultado.sort_values("puntaje", ascending=False, kind="stable")
            resultado["prioridad"] = range(1, len(resultado) + 1)
            n_llamar = int(np.ceil(len(resultado) * capacidad))
            resultado["llamar"] = np.where(resultado["prioridad"] <= n_llamar, "sí", "no")
            primeras = ["prioridad", "puntaje", "llamar"]
            resultado = resultado[primeras + [c for c in resultado.columns if c not in primeras]]

            a, b = st.columns(2)
            a.metric("Clientes evaluados", f"{len(resultado):,}")
            b.metric("Recomendados para llamar", f"{(resultado['llamar'] == 'sí').sum():,}")
            st.dataframe(resultado, hide_index=True, width="stretch",
                         column_config={"puntaje": st.column_config.ProgressColumn(
                             "puntaje", min_value=0.0, max_value=1.0, format="%.3f")})
            st.download_button("Descargar lista priorizada", resultado.to_csv(index=False).encode("utf-8"),
                               "clientes_priorizados.csv", "text/csv")

# --- Información ------------------------------------------------------------------------
with tab_info:
    st.subheader("Cómo funciona")
    st.markdown(
        "**Usuario → formulario o CSV → preprocesamiento (`src/features.py`) → modelo → puntaje y recomendación**\n\n"
        "El preprocesamiento y el modelo forman un solo `Pipeline` de scikit-learn guardado en "
        "`models/modelo_final.joblib`, de modo que la aplicación aplica exactamente las mismas "
        "transformaciones que se usaron al entrenar."
    )
    st.subheader("Resultados en la prueba final")
    st.write("1,814 contactos posteriores a los de entrenamiento, evaluados una sola vez. "
             "La regla prioriza a quienes aceptaron antes y después a los ya contactados.")
    res = pd.read_csv(config.REPORTS_DIR / "tf1_prueba_final.csv")
    captura = res[res["metrica"] == "captura_top20"].pivot(index="modelo", columns="tramo", values="valor")
    captura = captura.loc[res["modelo"].unique(), res["tramo"].unique()] * 100
    st.dataframe(captura.style.format("{:.1f} %"), width="stretch")
    st.caption("Captura: % de suscriptores que quedan en el 20 % con mayor puntaje de cada tramo. "
               "La logística se reporta como comparación y no reemplazó al modelo elegido tras ver la prueba.")
    st.subheader("Limitaciones")
    st.markdown(
        "- El modelo supera a la regla en el resto de mayo de 2009, pero es peor desde junio, cuando cambia la "
        "tasa de suscripción.\n"
        "- En validación, encontró solo al 6.8 % de los suscriptores del grupo con saldos bajos o negativos.\n"
        "- La edad pesa mucho, pero había pocos clientes mayores de 60 para entrenar. Usarla también puede causar un "
        "trato desigual.\n"
        "- Los datos son de un solo banco portugués, entre 2008 y 2010.\n"
        "- Las relaciones son asociaciones, no causas."
    )
