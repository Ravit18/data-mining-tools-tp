"""Entrena el modelo final y ejecuta la evaluación única sobre la prueba final.

Protocolo fijado antes de mirar los resultados:
- El modelo evaluado es `elegido` (notebook 03). Los demás solo sirven de comparación:
  ninguno lo reemplaza, sea cual sea el resultado.
- Principal: todos los modelos se entrenan con `pasado` y se evalúan en la prueba final,
  en total y por tramo, con intervalos bootstrap pareados frente a la regla de negocio.
- Complemento: entrenar con train + validation y evaluar en todo test (mismo periodo).
- El artefacto que usa la app es exactamente el modelo de la evaluación principal.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src import config, data, evaluate, features
from src import experiments as ex

CAPACIDAD = 0.20
METRICAS_IC = ["pr_auc", "roc_auc", "captura_top20", "captura_norm_top20", "precision_top20"]


def crear_modelos(seleccion):
    def desde(conf):
        return ex.crear_pipeline(conf["modelo"], conf["variante"], conf["params"])

    return {
        f"Elegido: {seleccion['elegido']['modelo']}": desde(seleccion["elegido"]),
        f"Comparación: {seleccion['comparacion']['modelo']}": desde(seleccion["comparacion"]),
        "TP1: HistGradientBoosting": features.build_pipeline(
            HistGradientBoostingClassifier(random_state=config.SEED)),
    }


def puntuar(modelos, entrenamiento, prueba):
    """Entrena cada modelo y devuelve sus puntajes en `prueba`, junto con los de la regla."""
    X, y = data.split_xy(entrenamiento)
    X_prueba, _ = data.split_xy(prueba)
    scores = {n: m.fit(X, y).predict_proba(X_prueba)[:, 1] for n, m in modelos.items()}
    scores["Regla de negocio"] = evaluate.business_rule_score(X_prueba).to_numpy()
    return scores


def tabla_metricas(y, scores):
    """Métricas con IC 95 % y diferencia de cada modelo frente a la regla."""
    boot = evaluate.bootstrap_metrics(y, scores)
    filas = []
    for metrica in METRICAS_IC:
        b = boot.pivot(index="remuestra", columns="modelo", values=metrica)
        punto = {n: evaluate.temporal_metrics(y, s)[metrica] for n, s in scores.items()}
        for n in scores:
            dif = b[n] - b["Regla de negocio"]
            filas.append({
                "modelo": n, "metrica": metrica, "valor": punto[n],
                "ic_inf": b[n].quantile(.025), "ic_sup": b[n].quantile(.975),
                "dif_regla": punto[n] - punto["Regla de negocio"],
                "dif_inf": dif.quantile(.025), "dif_sup": dif.quantile(.975),
            })
    return pd.DataFrame(filas)


def main():
    df = data.clean(data.load_raw())
    train, val, test = data.train_val_test_split(df)
    pasado, prueba = data.temporal_split(df)
    seleccion = ex.cargar_seleccion()

    modelos = crear_modelos(seleccion)
    scores = puntuar(modelos, pasado, prueba)
    y, orden = prueba["y"].to_numpy(), prueba["orden"].to_numpy()
    tramos = {
        "Total": np.ones(len(y), bool),
        "Resto de mayo 2009": orden < config.JUNE_2009_START,
        "Junio 2009 - nov. 2010": orden >= config.JUNE_2009_START,
    }
    principal = pd.concat([
        tabla_metricas(y[m], {n: s[m] for n, s in scores.items()}).assign(
            tramo=t, n=m.sum(), suscriptores=y[m].sum())
        for t, m in tramos.items()
    ])
    principal.to_csv(config.REPORTS_DIR / "tf1_prueba_final.csv", index=False)
    pd.DataFrame({"orden": orden, "y": y, **scores}).to_csv(
        config.REPORTS_DIR / "tf1_prueba_final_puntajes.csv", index=False)

    # El artefacto se guarda antes del complemento, que vuelve a entrenar otros modelos.
    nombre, modelo = next(iter(modelos.items()))
    oos = ex.predicciones_fuera_de_muestra(seleccion["elegido"], pasado, CAPACIDAD)
    X, _ = data.split_xy(pasado)
    joblib.dump({
        "pipeline": modelo,
        "modelo": seleccion["elegido"]["modelo"],
        "variante": seleccion["elegido"]["variante"],
        "columnas_entrada": [c for c in X.columns if c not in ("month", "day")]
        if not ex.VARIANTES[seleccion["elegido"]["variante"]]["usar_fecha"] else list(X.columns),
        "capacidad": CAPACIDAD,
        "puntajes_referencia": np.sort(oos["puntaje"].to_numpy()),
    }, config.FINAL_MODEL, compress=3)

    complemento = tabla_metricas(test["y"].to_numpy(),
                                 puntuar(crear_modelos(seleccion), pd.concat([train, val]), test))
    complemento.to_csv(config.REPORTS_DIR / "tf1_test_completo.csv", index=False)
    print(f"{nombre}: modelo guardado en {config.FINAL_MODEL.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
