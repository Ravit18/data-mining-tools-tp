"""Segmentación de clientes por perfil (K-Means); se usa para analizar dónde falla el modelo."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config
from src.features import signed_log

# Solo perfil: sin datos de la campaña, del historial ni del resultado.
PERFIL_NUM = ["age"]
PERFIL_LOG = ["balance"]
PERFIL_CAT = ["job", "marital", "education", "default", "housing", "loan"]
PERFIL = PERFIL_NUM + PERFIL_LOG + PERFIL_CAT


def preprocesador_perfil():
    return ColumnTransformer([
        ("num", StandardScaler(), PERFIL_NUM),
        ("log", Pipeline([("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]), PERFIL_LOG),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), PERFIL_CAT),
    ], verbose_feature_names_out=False)


def pipeline_segmentos(k, seed=config.SEED):
    return Pipeline([("perfil", preprocesador_perfil()),
                     ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=seed))])


def comparar_k(X, ks=range(2, 9), n_remuestras=10, seed=config.SEED):
    """Silueta y estabilidad de cada k.

    La estabilidad es el ARI promedio entre los grupos de todos los datos y los que se
    obtienen al ajustar con mitades aleatorias (1 = mismos grupos, 0 = coincidencia al azar).
    """
    Z = preprocesador_perfil().fit_transform(X[PERFIL])
    rng = np.random.default_rng(seed)
    mitades = [rng.choice(len(Z), len(Z) // 2, replace=False) for _ in range(n_remuestras)]
    filas = []
    for k in ks:
        base = KMeans(k, n_init=10, random_state=seed).fit(Z)
        aris = [adjusted_rand_score(base.labels_, KMeans(k, n_init=10, random_state=seed).fit(Z[m]).predict(Z))
                for m in mitades]
        filas.append({"k": k, "inercia": base.inertia_,
                      "silueta": silhouette_score(Z, base.labels_, sample_size=5000, random_state=seed),
                      "ari_medio": np.mean(aris), "ari_min": np.min(aris)})
    return pd.DataFrame(filas).set_index("k")
