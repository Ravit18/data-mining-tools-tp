"""Preprocesamiento reproducible: variables derivadas + ColumnTransformer."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


def add_features(X):
    """Transformaciones fila a fila (sin parámetros aprendidos, no generan leakage).

    `pdays == -1` es un código para "nunca contactado", no una cantidad de días.
    Se separa en un indicador y se deja pdays en 0 para esos clientes.
    """
    X = X.copy()
    X["contactado_antes"] = (X["pdays"] != -1).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] != -1, 0)
    return X


def signed_log(x):
    """log1p que conserva el signo; `balance` tiene saldos negativos."""
    return np.sign(x) * np.log1p(np.abs(x))


def build_preprocessor(extra_numeric=(), usar_fecha=True, usar_contact_unknown=True):
    """ColumnTransformer que se ajusta únicamente con los datos de entrenamiento.

    `extra_numeric` permite añadir columnas numéricas sin transformar; solo se usa
    para el experimento que mide cuánto infla las métricas la variable `duration`.
    `usar_fecha=False` descarta `month` y `day`. `usar_contact_unknown=False` imputa
    `contact` con la moda de train: borrar solo su columna one-hot no bastaría, porque
    los faltantes seguirían siendo las únicas filas con las demás columnas en cero.
    """
    fecha = () if usar_fecha else ("month", "day")
    nominales = [c for c in config.CAT_NOMINAL
                 if c not in fecha and (usar_contact_unknown or c != "contact")]
    num_scale = StandardScaler()
    num_signed_log = Pipeline([
        ("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    num_log = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    # Los faltantes en categóricas son informativos (dependen del periodo de la campaña),
    # por eso se conservan como categoría propia en lugar de imputar la moda.
    cat_nominal = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    cat_binary = OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)
    contact_moda = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        [
            ("num", num_scale, [c for c in config.NUM_SCALE if c not in fecha]),
            ("num_signed_log", num_signed_log, config.NUM_SIGNED_LOG),
            ("num_log", num_log, config.NUM_LOG),
            ("flags", "passthrough", config.NUM_FLAGS),
            ("cat", cat_nominal, nominales),
            ("contact", contact_moda, [] if usar_contact_unknown else ["contact"]),
            ("bin", cat_binary, config.CAT_BINARY),
            ("extra", "passthrough", list(extra_numeric)),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(model, extra_numeric=(), **opciones):
    """Pipeline completo: derivadas -> preprocesamiento -> modelo."""
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("preprocess", build_preprocessor(extra_numeric, **opciones)),
        ("model", model),
    ])
