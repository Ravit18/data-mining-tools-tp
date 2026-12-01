"""Contribuciones SHAP sumadas por variable original, para los notebooks y la app."""
import numpy as np
import pandas as pd
import shap

from src import config


def _variable_original(nombre):
    for col in config.CAT_NOMINAL + config.CAT_BINARY:
        if nombre.startswith(f"{col}_"):
            return col
    return nombre


def contribuciones(pipeline, X):
    """DataFrame (cliente x variable) con el aporte de cada variable a la probabilidad.

    Sumar las columnas one-hot de una misma variable es válido porque SHAP es aditivo.
    Solo admite modelos de árboles, como el elegido en el TF1.
    """
    Z = pipeline[:-1].transform(X)
    nombres = pipeline.named_steps["preprocess"].get_feature_names_out()
    valores = np.asarray(shap.TreeExplainer(pipeline.named_steps["model"])(Z, check_additivity=False).values)
    if valores.ndim == 3:
        valores = valores[:, :, 1]
    tabla = pd.DataFrame(valores, columns=nombres, index=X.index)
    return tabla.T.groupby(_variable_original, sort=False).sum().T
