"""
LASSO (regresión lineal con regularización L1)
==============================================

QUÉ ES
    Una regresión lineal que penaliza la suma de los valores absolutos de los
    coeficientes. A diferencia de ridge, esta penalización lleva muchos
    coeficientes exactamente a 0: el modelo elige solo, qué variables usar.

CUÁNDO USARLO
    - Muchas variables y sospechas que solo unas pocas importan.
    - Cuando quieres un modelo lineal sencillo con pocas variables (selección automática).
    - Para descubrir qué variables aportan algo.

VENTAJAS
    + Selección de variables automática: modelos más simples de explicar.
    + Rápido e interpretable.

INCONVENIENTES
    - Con variables muy correlacionadas elige una casi al azar y descarta las demás.
    - Con alpha alto puede eliminar variables útiles y quedarse corto.
    - Sigue siendo lineal y NECESITA datos escalados (lo hace el preprocesador).
    - Si quieres algo intermedio entre ridge y lasso: ElasticNet de sklearn.

HIPERPARÁMETROS CLAVE
    alpha   fuerza de la regularización. Más alto = más coeficientes a 0.
            Se busca en escala logarítmica.

PROBARLO (desde la raíz del repo):
    python -m modelos.regresion.lasso
"""

from scipy.stats import loguniform
from sklearn.linear_model import Lasso

NOMBRE = "lasso"
TIPO = "regresion"

MODELO = Lasso(alpha=1.0, max_iter=10_000)

GRID = {
    "modelo__alpha": loguniform(1e-4, 1e2),
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd
    from sklearn.datasets import load_diabetes

    from modelos.entrenamiento import entrenar, optimizar
    from modelos.evaluacion import evaluar_regresion
    from modelos.preprocesado import dividir

    df = load_diabetes(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Con parámetros por defecto ---")
    base = entrenar(MODELO, X_train, y_train)
    evaluar_regresion(base, X_test, y_test)

    print("\n--- Efecto de alpha: cuántas variables sobreviven ---")
    for alpha in [0.01, 0.5, 2, 5, 10, 20]:
        m = entrenar(MODELO, X_train, y_train, alpha=alpha)
        vivas = (m.named_steps["modelo"].coef_ != 0).sum()
        print(f"  alpha={alpha:<5} variables usadas={vivas:2}/{X_train.shape[1]}  R² test={m.score(X_test, y_test):.4f}")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=20, cv=5)
    mejor = busqueda.best_estimator_
    evaluar_regresion(mejor, X_test, y_test)

    coef = pd.Series(mejor.named_steps["modelo"].coef_, index=mejor.named_steps["prep"].get_feature_names_out())
    print("Variables descartadas:", list(coef[coef == 0].index) or "ninguna")