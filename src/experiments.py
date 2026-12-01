"""Búsqueda de hiperparámetros del TF1 (Optuna) con registro en MLflow.

Todo se evalúa en las ventanas de `data.temporal_folds`; la prueba final no interviene.
"""
import json

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src import config, data, evaluate, features

N_TRIALS = 40
EXPERIMENTO = "tf1_experimentacion"

# Ambos diccionarios van de lo más simple a lo más complejo: ese orden resuelve los empates.
# Una variante es más simple cuantos menos marcadores de periodo usa.
VARIANTES = {
    "sin fecha ni unknown": {"usar_fecha": False, "usar_contact_unknown": False},
    "sin fecha": {"usar_fecha": False, "usar_contact_unknown": True},
    "sin unknown": {"usar_fecha": True, "usar_contact_unknown": False},
    "completa": {"usar_fecha": True, "usar_contact_unknown": True},
}


def _espacio_logistica(trial):
    return {
        "C": trial.suggest_float("C", 1e-3, 10, log=True),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


def _espacio_hgb(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_iter": trial.suggest_int("max_iter", 50, 500, step=50),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 63, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 200, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10, log=True),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


def _espacio_rf(trial):
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 100, log=True),
        "max_features": trial.suggest_float("max_features", 0.1, 0.8),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced_subsample"]),
    }


ESPACIOS = {
    "Regresión logística": _espacio_logistica,
    "HistGradientBoosting": _espacio_hgb,
    "Random Forest": _espacio_rf,
}


def crear_modelo(modelo, params):
    if modelo == "Regresión logística":
        return LogisticRegression(max_iter=5000, **params)
    if modelo == "HistGradientBoosting":
        # La parada temprana separa filas al azar, lo que mezclaría periodos.
        return HistGradientBoostingClassifier(early_stopping=False, random_state=config.SEED, **params)
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=config.SEED, **params)


def crear_pipeline(modelo, variante, params):
    return features.build_pipeline(crear_modelo(modelo, params), **VARIANTES[variante])


def puntajes_por_ventana(pipeline, pasado):
    """Entrena en cada ventana y devuelve [(y_val, puntajes)]."""
    X, y = data.split_xy(pasado)
    salida = []
    for tr, va in data.temporal_folds(pasado):
        pipeline.fit(X.iloc[tr], y.iloc[tr])
        salida.append((y.iloc[va].to_numpy(), pipeline.predict_proba(X.iloc[va])[:, 1]))
    return salida


def cargar_seleccion():
    """Configuraciones fijadas en el notebook 03: `elegido` y `comparacion`."""
    return json.loads(config.SELECTED_JSON.read_text(encoding="utf-8"))


def predicciones_fuera_de_muestra(conf, pasado, capacidad=0.20):
    """Filas de las ventanas de validación con su puntaje y la decisión top-20 % de su ventana."""
    pipe = crear_pipeline(conf["modelo"], conf["variante"], conf["params"])
    partes = []
    for i, ((_, va), (_, s)) in enumerate(zip(data.temporal_folds(pasado),
                                              puntajes_por_ventana(pipe, pasado)), 1):
        n_top = int(np.ceil(len(va) * capacidad))
        puesto = pd.Series(s).rank(ascending=False, method="first").to_numpy()
        partes.append(pasado.iloc[va].assign(ventana=i, puntaje=s, llamar=puesto <= n_top))
    oos = pd.concat(partes)
    oos["resultado"] = np.select(
        [oos["llamar"] & (oos["y"] == 1), oos["llamar"], oos["y"] == 1],
        ["Acierto (VP)", "Llamada sin venta (FP)", "Suscriptor omitido (FN)"],
        "Descarte correcto (VN)")
    return oos


def resumir(ventanas):
    """Promedio de cada métrica entre ventanas, más la PR-AUC de cada ventana."""
    filas = [evaluate.temporal_metrics(y, s) for y, s in ventanas]
    resumen = {k: float(np.mean([f[k] for f in filas])) for k in filas[0]}
    resumen |= {f"pr_auc_v{i}": float(f["pr_auc"]) for i, f in enumerate(filas, 1)}
    return resumen


def buscar(modelo, variante, pasado, n_trials=N_TRIALS):
    """Un estudio de Optuna; cada prueba queda como una ejecución de MLflow."""

    def objetivo(trial):
        params = ESPACIOS[modelo](trial)
        with mlflow.start_run(run_name=f"{modelo} | {variante} | {trial.number}") as run:
            metricas = resumir(puntajes_por_ventana(crear_pipeline(modelo, variante, params), pasado))
            mlflow.set_tags({"modelo": modelo, "variante": variante})
            mlflow.log_params({**params, "trial": trial.number, "semilla": config.SEED})
            mlflow.log_metrics(metricas)
        trial.set_user_attr("params", params)
        trial.set_user_attr("metricas", metricas)
        trial.set_user_attr("run_id", run.info.run_id)
        return metricas["pr_auc"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudio = optuna.create_study(direction="maximize",
                                  sampler=optuna.samplers.TPESampler(seed=config.SEED))
    estudio.optimize(objetivo, n_trials=n_trials)
    return pd.DataFrame([
        {"modelo": modelo, "variante": variante, "trial": t.number, **t.user_attrs["metricas"],
         "params": json.dumps(t.user_attrs["params"]), "run_id": t.user_attrs["run_id"]}
        for t in estudio.trials
    ])


def buscar_todo(pasado, n_trials=N_TRIALS):
    mlflow.set_tracking_uri(f"sqlite:///{(config.ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(EXPERIMENTO)
    return pd.concat([buscar(m, v, pasado, n_trials) for m in ESPACIOS for v in VARIANTES],
                     ignore_index=True)


def mejores_por_combinacion(pruebas):
    """La mejor prueba de cada modelo y variante, de mayor a menor PR-AUC promedio."""
    idx = pruebas.groupby(["modelo", "variante"])["pr_auc"].idxmax()
    return pruebas.loc[idx].sort_values("pr_auc", ascending=False).reset_index(drop=True)


def bootstrap_promedio(ventanas_por_modelo, metrica="pr_auc", n_boot=1000):
    """Bootstrap pareado de la métrica promedio entre ventanas (remuestra x modelo)."""
    n_ventanas = len(next(iter(ventanas_por_modelo.values())))
    tablas = []
    for i in range(n_ventanas):
        y = next(iter(ventanas_por_modelo.values()))[i][0]
        scores = {nombre: v[i][1] for nombre, v in ventanas_por_modelo.items()}
        b = evaluate.bootstrap_metrics(y, scores, n_boot=n_boot, seed=config.SEED + i)
        tablas.append(b.pivot(index="remuestra", columns="modelo", values=metrica))
    return sum(tablas) / n_ventanas


def seleccionar(mejores, boot):
    """Regla de 1 error estándar: entre los empatados con el líder, gana el más simple.

    `boot` tiene una columna "modelo | variante" por fila de `mejores`.
    """
    tabla = mejores.copy()
    tabla["clave"] = tabla["modelo"] + " | " + tabla["variante"]
    lider = tabla.loc[tabla["pr_auc"].idxmax()]
    tabla["dif_lider"] = lider["pr_auc"] - tabla["pr_auc"]
    tabla["ee_dif"] = [(boot[lider["clave"]] - boot[c]).std() for c in tabla["clave"]]
    tabla["empatado"] = tabla["dif_lider"] <= tabla["ee_dif"]
    orden_modelo = {m: i for i, m in enumerate(ESPACIOS)}
    orden_variante = {v: i for i, v in enumerate(VARIANTES)}
    empatados = tabla[tabla["empatado"]]
    complejidad = empatados["modelo"].map(orden_modelo) * 10 + empatados["variante"].map(orden_variante)
    return tabla, tabla.loc[complejidad.idxmin()]


if __name__ == "__main__":
    pasado, _ = data.temporal_split(data.clean(data.load_raw()))
    pruebas = buscar_todo(pasado)
    pruebas.to_csv(config.EXPERIMENTS_CSV, index=False)
    print(f"Guardadas {len(pruebas)} pruebas en {config.EXPERIMENTS_CSV.relative_to(config.ROOT)}")
