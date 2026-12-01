"""Métricas para un problema de priorización de llamadas con clase positiva minoritaria."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src import config


def capture_at_k(y_true, scores, k=0.20):
    """Fracción de los suscriptores que quedan dentro del top-k% con mayor score.

    Si hay empate en el puntaje de corte, usa el valor esperado de desempatar al azar.
    Desempatar por posición sesga el resultado cuando las filas están ordenadas por fecha.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    n_top = int(np.ceil(len(y_true) * k))
    corte = np.sort(scores)[-n_top]
    arriba, empate = scores > corte, scores == corte
    captados = y_true[arriba].sum() + (n_top - arriba.sum()) * y_true[empate].mean()
    return captados / y_true.sum()


def ranking_metrics(y_true, scores, k=0.20):
    """Métricas que no dependen de un umbral."""
    captura = capture_at_k(y_true, scores, k)
    return {
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        f"captura_top{int(k * 100)}": captura,
        f"lift_top{int(k * 100)}": captura / k,
    }


def temporal_metrics(y_true, scores, k=0.20):
    """Métricas de ranking más dos que tienen en cuenta la tasa de suscripción del periodo.

    Si la tasa supera k, ni un modelo perfecto capta a todos los suscriptores en el top-k%.
    La captura normalizada divide la captura entre ese máximo posible.
    """
    y_true = np.asarray(y_true)
    n_top, positivos = int(np.ceil(len(y_true) * k)), y_true.sum()
    captura = capture_at_k(y_true, scores, k)
    pct = int(k * 100)
    return {
        **ranking_metrics(y_true, scores, k),
        f"captura_max_top{pct}": min(1.0, n_top / positivos),
        f"captura_norm_top{pct}": captura / min(1.0, n_top / positivos),
        f"precision_top{pct}": captura * positivos / n_top,
    }


def business_rule_score(X):
    """Regla de negocio del TP1: 3 = aceptó antes, 1 = fue contactado antes, 0 = resto."""
    return (X["poutcome"] == "success").astype(int) * 2 + (X["pdays"] != -1).astype(int)


def bootstrap_metrics(y_true, scores_por_modelo, n_boot=1000, seed=config.SEED):
    """Métricas por remuestra en formato largo (remuestra, modelo, métricas).

    Todos los modelos comparten las mismas remuestras, así que se pueden restar
    entre sí para obtener el intervalo de una diferencia.
    """
    y_true = np.asarray(y_true)
    scores = {nombre: np.asarray(s) for nombre, s in scores_por_modelo.items()}
    rng = np.random.default_rng(seed)
    filas = []
    for b in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        for nombre, s in scores.items():
            filas.append({"remuestra": b, "modelo": nombre, **temporal_metrics(y_true[idx], s[idx])})
    return pd.DataFrame(filas)


def threshold_metrics(y_true, scores, threshold):
    """Métricas de la decisión llamar / no llamar para un umbral dado."""
    pred = (np.asarray(scores) >= threshold).astype(int)
    return {
        "umbral": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "pct_llamados": pred.mean(),
    }


def gain_curve(y_true, scores):
    """Curva de ganancia acumulada: % de clientes llamados vs % de suscriptores captados.

    Los empates se reparten por su tasa promedio, igual que en `capture_at_k`.
    """
    y_true = np.asarray(y_true)
    orden = np.argsort(-np.asarray(scores), kind="stable")
    y_esperado = pd.Series(y_true).groupby(np.asarray(scores)).transform("mean").to_numpy()
    captados = np.cumsum(y_esperado[orden]) / y_true.sum()
    llamados = np.arange(1, len(y_true) + 1) / len(y_true)
    return pd.DataFrame({"pct_llamados": llamados, "pct_captados": captados})
