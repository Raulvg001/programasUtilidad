"""
RIDGE (regresión lineal con regularización L2)
==============================================

QUÉ ES
    Una regresión lineal que, además de minimizar el error, penaliza que los
    coeficientes sean grandes (suma de los coeficientes al cuadrado).
    Así los "encoge" hacia 0 y reparte el peso entre variables parecidas,
    en lugar de dar un coeficiente enorme a una y negativo a otra.

CUÁNDO USARLO
    - Igual que la lineal, pero con variables correlacionadas entre sí.
    - Muchas columnas en relación al número de filas.
    - Cuando la lineal sobreajusta (va mucho mejor en train que en test).

VENTAJAS
    + Tan rápido e interpretable como la lineal.
    + Coeficientes estables aunque haya multicolinealidad.
    + Casi nunca es peor que la lineal si se ajusta alpha.

INCONVENIENTES
    - Sigue siendo lineal.
    - No elimina variables: todas mantienen algo de peso (para eso, lasso).
    - NECESITA datos escalados para que la penalización sea justa (ya lo hace el preprocesador).

HIPERPARÁMETROS CLAVE
    alpha   fuerza de la regularización. 0 = regresión lineal normal;
            más alto = coeficientes más pequeños y modelo más simple.
            Se busca en escala logarítmica (0.001, 0.01, 0.1, 1, 10, 100...).

PROBARLO (desde la raíz del repo):
    python -m modelos.regresion.ridge
"""

from scipy.stats import loguniform
from sklearn.linear_model import Ridge

NOMBRE = "ridge"
TIPO = "regresion"

MODELO = Ridge(alpha=1.0)

GRID = {
    "modelo__alpha": loguniform(1e-3, 1e3),
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import numpy as np
    from sklearn.datasets import load_diabetes

    from modelos.entrenamiento import entrenar, optimizar
    from modelos.evaluacion import evaluar_regresion
    from modelos.preprocesado import dividir

    df = load_diabetes(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Con parámetros por defecto ---")
    base = entrenar(MODELO, X_train, y_train)
    evaluar_regresion(base, X_test, y_test)

    print("\n--- Efecto de alpha: los coeficientes se encogen ---")
    for alpha in [0.001, 1, 10, 100, 1000]:
        m = entrenar(MODELO, X_train, y_train, alpha=alpha)
        tam = np.abs(m.named_steps["modelo"].coef_).sum()
        print(f"  alpha={alpha:<6} suma|coef|={tam:7.1f}  R² test={m.score(X_test, y_test):.4f}")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=20, cv=5)
    evaluar_regresion(busqueda.best_estimator_, X_test, y_test)