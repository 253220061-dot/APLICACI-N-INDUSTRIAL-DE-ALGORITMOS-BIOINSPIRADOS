"""
================================================================================
UNIVERSIDAD POLITÉCNICA METROPOLITANA DE HIDALGO (UPMH)
MAESTRÍA EN INTELIGENCIA ARTIFICIAL
--------------------------------------------------------------------------------
Asignatura : Algoritmos Evolutivos
Docente    : Dr. Jaime Aguilar Ortiz
Actividad  : Actividad 09 - Aplicación Industrial de Algoritmos Bioinspirados
Título     : Optimización mediante Algoritmos Genéticos (AG) para la Selección de
             Variables Espectrales y Clasificación Litológica-Hidrotermal en
             Cartografía Geológica y Teledetección
Subtítulo  : Integración de Índices Minerales, Derivados del MDE y Control de
             Campo (Ground Truth) mediante Python y ArcGIS Pro
Autor      : Ing. Eduardo Taurino Martínez Morales
Fecha      : 08/12/2026
Módulo     : 02_algoritmo_genetico_prospectividad.py - Motor evolutivo (AG),
             validación estadística y generación de gráficas (300 dpi)
================================================================================
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split


# ------------------------------------------------------------------------------
# 1. RUTAS E HIPERPARÁMETROS DEL ALGORITMO GENÉTICO
# ------------------------------------------------------------------------------
RUTA_RAIZ = Path(r"C:\ATLAS GEOLOGICO\Tarea 9")
RUTA_DATASET = RUTA_RAIZ / "02_preprocesamiento/ground_truth/dataset_entrenamiento_e14d54.csv"
DIR_TABLAS = RUTA_RAIZ / "05_resultados_reporte/tablas"
DIR_GRAFICAS = RUTA_RAIZ / "05_resultados_reporte/graficas"

# Configuración evolutiva
TAMANO_POBLACION = 80
NUM_GENERACIONES = 120
PROB_CRUCE = 0.80
ALPHA_BLX = 0.25
LAMBDA_PARSIMONIA = 0.03
ELITISMO = 2
TAMANO_TORNEO = 3
PACIENCIA_PARO = 30
SEMILLA = 42


# ------------------------------------------------------------------------------
# 2. CLASE DEL ALGORITMO GENÉTICO HÍBRIDO (SELECCIÓN + PONDERACIÓN + UMBRAL)
# ------------------------------------------------------------------------------
class AlgoritmoGeneticoProspectividad:
    """
    Algoritmo Genético con codificación híbrida:
      - Genes [0 : m]      -> s_j in {0, 1} (selección binaria de capas GIS)
      - Genes [m : 2m]     -> w_j in [0, 1] (pesos continuos de fusión)
      - Gen   [2m]         -> theta in [0.20, 0.80] (umbral de decisión)
    """

    def __init__(
        self,
        num_variables: int,
        tamano_poblacion: int = TAMANO_POBLACION,
        num_generaciones: int = NUM_GENERACIONES,
        prob_cruce: float = PROB_CRUCE,
        alpha_blx: float = ALPHA_BLX,
        lambda_parsimonia: float = LAMBDA_PARSIMONIA,
        elitismo: int = ELITISMO,
        tamano_torneo: int = TAMANO_TORNEO,
        paciencia: int = PACIENCIA_PARO,
        semilla: int = SEMILLA,
    ) -> None:
        self.m = num_variables
        self.tam_pob = tamano_poblacion
        self.n_gen = num_generaciones
        self.p_cruce = prob_cruce
        self.alpha_blx = alpha_blx
        self.lam = lambda_parsimonia
        self.elitismo = elitismo
        self.k_torneo = tamano_torneo
        self.paciencia = paciencia
        self.p_mut = 1.0 / max(self.m, 1)
        self.rng = np.random.default_rng(semilla)

        self.historial_mejor_fitness: list[float] = []
        self.historial_media_fitness: list[float] = []
        self.historial_vars_activas: list[int] = []
        self.mejor_cromosoma: np.ndarray | None = None
        self.mejor_fitness: float = -np.inf

    def _inicializar_poblacion(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Genera población inicial diversa asegurando >= 2 variables activas."""
        S = self.rng.integers(0, 2, size=(self.tam_pob, self.m))
        for i in range(self.tam_pob):
            if np.sum(S[i]) < 2:
                idx = self.rng.choice(self.m, size=2, replace=False)
                S[i, idx] = 1
        W = self.rng.uniform(0.05, 1.0, size=(self.tam_pob, self.m))
        T = self.rng.uniform(0.30, 0.70, size=self.tam_pob)
        return S, W, T

    @staticmethod
    def calcular_favorabilidad(
        X: np.ndarray, s: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        """Calcula el índice continuo F(x) in [0, 1] mediante suma ponderada normalizada."""
        pesos_efectivos = s.astype(np.float64) * w
        suma_pesos = float(np.sum(pesos_efectivos))
        if suma_pesos <= 1e-8:
            return np.full(X.shape[0], 0.5, dtype=np.float64)
        return (X @ pesos_efectivos) / (suma_pesos + 1e-8)

    def _evaluar_individuo(
        self,
        X: np.ndarray,
        y: np.ndarray,
        s: np.ndarray,
        w: np.ndarray,
        theta: float,
        skf: StratifiedKFold,
    ) -> float:
        """Evalúa aptitud J(c) = F1_CV - lambda * (vars_activas / m)."""
        n_activas = int(np.sum(s))
        if n_activas < 2:
            return -1.0

        scores_cv = []
        for idx_tr, idx_va in skf.split(X, y):
            f_val = self.calcular_favorabilidad(X[idx_va], s, w)
            y_pred = (f_val >= theta).astype(int)
            scores_cv.append(f1_score(y[idx_va], y_pred, zero_division=0))

        f1_promedio = float(np.mean(scores_cv))
        penalizacion = self.lam * (n_activas / self.m)
        return f1_promedio - penalizacion

    def _seleccion_torneo(self, fitness: np.ndarray) -> int:
        """Selección determinística por torneo de tamaño k."""
        candidatos = self.rng.choice(self.tam_pob, size=self.k_torneo, replace=False)
        ganador = candidatos[int(np.argmax(fitness[candidatos]))]
        return int(ganador)

    def _cruzar(
        self,
        s1: np.ndarray,
        w1: np.ndarray,
        t1: float,
        s2: np.ndarray,
        w2: np.ndarray,
        t2: float,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, float],
        tuple[np.ndarray, np.ndarray, float],
    ]:
        """Cruce uniforme en genes binarios y cruce BLX-alpha en genes continuos."""
        if self.rng.random() >= self.p_cruce:
            return (s1.copy(), w1.copy(), t1), (s2.copy(), w2.copy(), t2)

        # Cruce uniforme para selección binaria
        mascara = self.rng.random(self.m) < 0.5
        cs1 = np.where(mascara, s1, s2)
        cs2 = np.where(mascara, s2, s1)

        # Cruce BLX-alpha para pesos continuos
        d_w = np.abs(w1 - w2)
        low_w = np.clip(np.minimum(w1, w2) - self.alpha_blx * d_w, 0.0, 1.0)
        high_w = np.clip(np.maximum(w1, w2) + self.alpha_blx * d_w, 0.0, 1.0)
        cw1 = self.rng.uniform(low_w, high_w)
        cw2 = self.rng.uniform(low_w, high_w)

        # Cruce BLX-alpha para umbral theta
        d_t = abs(t1 - t2)
        low_t = float(np.clip(min(t1, t2) - self.alpha_blx * d_t, 0.20, 0.80))
        high_t = float(np.clip(max(t1, t2) + self.alpha_blx * d_t, 0.20, 0.80))
        ct1 = float(self.rng.uniform(low_t, high_t))
        ct2 = float(self.rng.uniform(low_t, high_t))

        return (cs1, cw1, ct1), (cs2, cw2, ct2)

    def _mutar(
        self, s: np.ndarray, w: np.ndarray, theta: float
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Mutación bit-flip en genes binarios y perturbación gaussiana en continuos."""
        # Mutación binaria
        flip = self.rng.random(self.m) < self.p_mut
        s_mut = np.where(flip, 1 - s, s)
        if np.sum(s_mut) < 2:
            idx = self.rng.choice(self.m, size=2, replace=False)
            s_mut[idx] = 1

        # Mutación continua de pesos
        mut_w = self.rng.random(self.m) < self.p_mut
        ruido_w = self.rng.normal(0.0, 0.12, size=self.m)
        w_mut = np.where(mut_w, np.clip(w + ruido_w, 0.0, 1.0), w)

        # Mutación de umbral
        t_mut = theta
        if self.rng.random() < self.p_mut:
            t_mut = float(np.clip(theta + self.rng.normal(0.0, 0.04), 0.20, 0.80))

        return s_mut, w_mut, t_mut

    def ajustar(self, X_train: np.ndarray, y_train: np.ndarray) -> dict:
        """Ejecuta el ciclo evolutivo completo."""
        S, W, T = self._inicializar_poblacion()
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

        sin_mejora = 0
        mejor_previo = -np.inf

        for gen in range(1, self.n_gen + 1):
            fitness = np.array(
                [
                    self._evaluar_individuo(X_train, y_train, S[i], W[i], float(T[i]), skf)
                    for i in range(self.tam_pob)
                ],
                dtype=np.float64,
            )

            orden = np.argsort(fitness)[::-1]
            S, W, T, fitness = S[orden], W[orden], T[orden], fitness[orden]

            fit_max = float(fitness[0])
            fit_med = float(np.mean(fitness))
            vars_act = int(np.sum(S[0]))

            self.historial_mejor_fitness.append(fit_max)
            self.historial_media_fitness.append(fit_med)
            self.historial_vars_activas.append(vars_act)

            if fit_max > self.mejor_fitness:
                self.mejor_fitness = fit_max
                self.mejor_cromosoma = np.concatenate([S[0], W[0], [T[0]]])

            if fit_max - mejor_previo > 1e-4:
                sin_mejora = 0
                mejor_previo = fit_max
            else:
                sin_mejora += 1

            if gen == 1 or gen % 15 == 0 or sin_mejora >= self.paciencia:
                print(
                    f"  Gen {gen:03d}/{self.n_gen:03d} | "
                    f"Mejor Aptitud: {fit_max:.4f} | "
                    f"Aptitud Media: {fit_med:.4f} | "
                    f"Variables Activas: {vars_act}/{self.m}"
                )

            if sin_mejora >= self.paciencia:
                print(f"  [PARO TEMPRANO] Convergencia estable tras {self.paciencia} generaciones.")
                break

            # Construcción de la siguiente generación con elitismo
            nueva_S = [S[e].copy() for e in range(self.elitismo)]
            nueva_W = [W[e].copy() for e in range(self.elitismo)]
            nueva_T = [float(T[e]) for e in range(self.elitismo)]

            while len(nueva_S) < self.tam_pob:
                p1 = self._seleccion_torneo(fitness)
                p2 = self._seleccion_torneo(fitness)
                hijo1, hijo2 = self._cruzar(
                    S[p1], W[p1], float(T[p1]), S[p2], W[p2], float(T[p2])
                )
                for h_s, h_w, h_t in (hijo1, hijo2):
                    if len(nueva_S) < self.tam_pob:
                        ms, mw, mt = self._mutar(h_s, h_w, h_t)
                        nueva_S.append(ms)
                        nueva_W.append(mw)
                        nueva_T.append(mt)

            S = np.array(nueva_S, dtype=int)
            W = np.array(nueva_W, dtype=np.float64)
            T = np.array(nueva_T, dtype=np.float64)

        assert self.mejor_cromosoma is not None
        s_opt = self.mejor_cromosoma[: self.m].astype(int)
        w_opt = self.mejor_cromosoma[self.m : 2 * self.m]
        theta_opt = float(self.mejor_cromosoma[2 * self.m])

        return {
            "s_opt": s_opt,
            "w_opt": w_opt,
            "theta_opt": theta_opt,
            "mejor_fitness": self.mejor_fitness,
            "generaciones_ejecutadas": len(self.historial_mejor_fitness),
        }


# ------------------------------------------------------------------------------
# 3. EVALUACIÓN ESTADÍSTICA Y GENERACIÓN DE GRÁFICAS DE REPORTE
# ------------------------------------------------------------------------------
def calcular_metricas_modelo(
    y_true: np.ndarray, scores: np.ndarray, umbral: float, nombre_modelo: str
) -> dict:
    """Calcula batería completa de métricas de clasificación cartográfica."""
    y_pred = (scores >= umbral).astype(int)
    return {
        "Modelo": nombre_modelo,
        "Umbral_Decision": round(float(umbral), 4),
        "Exactitud_Global": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Sensibilidad_Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Indice_Kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, scores)), 4),
    }


def generar_graficas_reporte(
    ag: AlgoritmoGeneticoProspectividad,
    nombres_vars: list[str],
    s_opt: np.ndarray,
    w_opt: np.ndarray,
    y_test: np.ndarray,
    scores_ag_test: np.ndarray,
    scores_base_test: np.ndarray,
    theta_opt: float,
) -> None:
    """Genera 3 figuras de alta resolución (300 dpi) para el documento Word."""
    DIR_GRAFICAS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

    # --- FIGURA 1: CURVA DE CONVERGENCIA EVOLUTIVA ---
    generaciones = np.arange(1, len(ag.historial_mejor_fitness) + 1)
    fig, ax1 = plt.subplots(figsize=(8.5, 4.5), dpi=300)

    l1 = ax1.plot(
        generaciones,
        ag.historial_mejor_fitness,
        color="#1B4F72",
        linewidth=2.2,
        label="Mejor Aptitud $\\mathcal{J}(\\mathbf{c}^*)$",
    )
    l2 = ax1.plot(
        generaciones,
        ag.historial_media_fitness,
        color="#5DADE2",
        linestyle="--",
        linewidth=1.5,
        label="Aptitud Media Poblacional",
    )
    ax1.set_xlabel("Generación")
    ax1.set_ylabel("Función de Aptitud Regularizada", color="#1B4F72")
    ax1.tick_params(axis="y", labelcolor="#1B4F72")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    l3 = ax2.step(
        generaciones,
        ag.historial_vars_activas,
        where="post",
        color="#B03A2E",
        alpha=0.75,
        linewidth=1.5,
        label="Variables Activas ($\\sum s_j$)",
    )
    ax2.set_ylabel("Número de Capas Seleccionadas", color="#B03A2E")
    ax2.set_ylim(0, len(nombres_vars) + 1)
    ax2.tick_params(axis="y", labelcolor="#B03A2E")

    lineas = l1 + l2 + l3
    etiquetas = [str(l.get_label()) for l in lineas]
    ax1.legend(lineas, etiquetas, loc="lower right", frameon=True)
    plt.title("Convergencia Evolutiva del Algoritmo Genético — Carta E14-D54")
    plt.tight_layout()
    plt.savefig(DIR_GRAFICAS / "01_convergencia_AG_E14D54.png", dpi=300)
    plt.close(fig)

    # --- FIGURA 2: IMPORTANCIA RELATIVA DE VARIABLES SELECCIONADAS ---
    pesos_ef = s_opt * w_opt
    pesos_relativos = (pesos_ef / (np.sum(pesos_ef) + 1e-8)) * 100.0
    orden = np.argsort(pesos_relativos)

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
    colores = ["#1E8449" if s_opt[i] == 1 else "#BDC3C7" for i in orden]
    barras = ax.barh(
        [nombres_vars[i] for i in orden],
        pesos_relativos[orden],
        color=colores,
        edgecolor="#2C3E50",
        linewidth=0.6,
    )
    ax.set_xlabel("Contribución Relativa en el Índice de Favorabilidad (%)")
    ax.set_title("Selección de Variables y Pesos Óptimos Obtenidos por el AG")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax.set_xlim(0, max(pesos_relativos) * 1.18)

    for barra, idx in zip(barras, orden):
        val = pesos_relativos[idx]
        estado = f"{val:.1f}%" if s_opt[idx] == 1 else "Descartada (s=0)"
        ax.text(
            val + 0.4,
            barra.get_y() + barra.get_height() / 2.0,
            estado,
            va="center",
            fontsize=8.5,
            color="#1C2833" if s_opt[idx] == 1 else "#7F8C8D",
        )

    plt.tight_layout()
    plt.savefig(DIR_GRAFICAS / "02_pesos_variables_AG_E14D54.png", dpi=300)
    plt.close(fig)

    # --- FIGURA 3: MATRIZ DE CONFUSIÓN Y CURVA ROC (VALIDACIÓN CIEGA 30%) ---
    fig, (ax_cm, ax_roc) = plt.subplots(1, 2, figsize=(10.5, 4.5), dpi=300)

    y_pred_ag = (scores_ag_test >= theta_opt).astype(int)
    cm = confusion_matrix(y_test, y_pred_ag)
    im = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Fondo (0)", "Alteración (1)"])
    ax_cm.set_yticklabels(["Fondo (0)", "Alteración (1)"])
    ax_cm.set_xlabel("Clase Predicha por AG")
    ax_cm.set_ylabel("Clase Real (Ground Truth)")
    ax_cm.set_title("Matriz de Confusión — Validación Ciega (30%)")

    for i in range(2):
        for j in range(2):
            ax_cm.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if cm[i, j] > cm.max() / 2.0 else "black",
            )
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    fpr_ag, tpr_ag, _ = roc_curve(y_test, scores_ag_test)
    fpr_base, tpr_base, _ = roc_curve(y_test, scores_base_test)
    auc_ag = roc_auc_score(y_test, scores_ag_test)
    auc_base = roc_auc_score(y_test, scores_base_test)

    ax_roc.plot(
        fpr_ag,
        tpr_ag,
        color="#1B4F72",
        linewidth=2.2,
        label=f"Modelo Optimizado AG (AUC = {auc_ag:.3f})",
    )
    ax_roc.plot(
        fpr_base,
        tpr_base,
        color="#D35400",
        linestyle="--",
        linewidth=1.8,
        label=f"Modelo Base Sin Optimizar (AUC = {auc_base:.3f})",
    )
    ax_roc.plot([0, 1], [0, 1], color="#95A5A6", linestyle=":", label="Azar (AUC = 0.500)")
    ax_roc.set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)")
    ax_roc.set_ylabel("Tasa de Verdaderos Positivos (Sensibilidad)")
    ax_roc.set_title("Curva ROC Comparativa (Validación Ciega)")
    ax_roc.legend(loc="lower right", fontsize=8.5)
    ax_roc.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(DIR_GRAFICAS / "03_evaluacion_validacion_AG_E14D54.png", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------------------
# 4. FLUJO PRINCIPAL DE EJECUCIÓN
# ------------------------------------------------------------------------------
def ejecutar_optimizacion() -> None:
    print("=" * 80)
    print("FASE 3: OPTIMIZACIÓN MEDIANTE ALGORITMO GENÉTICO (CARTA E14-D54)")
    print("=" * 80)

    if not RUTA_DATASET.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {RUTA_DATASET}")

    df = pd.read_csv(RUTA_DATASET)
    cols_variables = [c for c in df.columns if c.startswith("B") and "_" in c]
    X = df[cols_variables].to_numpy(dtype=np.float64)
    y = df["Clase_Alteracion"].to_numpy(dtype=int)

    # Partición estratificada 70% entrenamiento / 30% validación ciega
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEMILLA
    )
    print(
        f"  Dataset cargado: {len(df)} estaciones | {len(cols_variables)} variables\n"
        f"  Partición: Entrenamiento = {len(X_train)} (70%) | Validación Ciega = {len(X_test)} (30%)\n"
    )

    ag = AlgoritmoGeneticoProspectividad(num_variables=len(cols_variables))
    resultado = ag.ajustar(X_train, y_train)

    s_opt = resultado["s_opt"]
    w_opt = resultado["w_opt"]
    theta_opt = resultado["theta_opt"]

    # Predicciones del modelo optimizado AG vs Modelo Base (pesos uniformes, theta=0.50)
    scores_ag_test = ag.calcular_favorabilidad(X_test, s_opt, w_opt)
    scores_base_test = ag.calcular_favorabilidad(
        X_test, np.ones(len(cols_variables), dtype=int), np.ones(len(cols_variables))
    )

    scores_ag_total = ag.calcular_favorabilidad(X, s_opt, w_opt)
    scores_base_total = ag.calcular_favorabilidad(
        X, np.ones(len(cols_variables), dtype=int), np.ones(len(cols_variables))
    )

    metricas = [
        calcular_metricas_modelo(
            y_test, scores_base_test, 0.50, "Modelo Base (Pesos Uniformes) - Validación 30%"
        ),
        calcular_metricas_modelo(
            y_test, scores_ag_test, theta_opt, "Modelo Optimizado AG - Validación 30%"
        ),
        calcular_metricas_modelo(
            y, scores_base_total, 0.50, "Modelo Base (Pesos Uniformes) - Dataset Completo"
        ),
        calcular_metricas_modelo(
            y, scores_ag_total, theta_opt, "Modelo Optimizado AG - Dataset Completo"
        ),
    ]
    df_metricas = pd.DataFrame(metricas)

    # Tabla de pesos y selección de variables
    pesos_efectivos = s_opt * w_opt
    pesos_norm = pesos_efectivos / (np.sum(pesos_efectivos) + 1e-8)
    df_pesos = pd.DataFrame(
        {
            "Variable": cols_variables,
            "Seleccionada_s": s_opt,
            "Peso_Crudo_w": np.round(w_opt, 4),
            "Peso_Efectivo_sw": np.round(pesos_efectivos, 4),
            "Contribucion_Porcentual": np.round(pesos_norm * 100.0, 2),
        }
    ).sort_values(by="Contribucion_Porcentual", ascending=False)

    DIR_TABLAS.mkdir(parents=True, exist_ok=True)
    df_metricas.to_csv(
        DIR_TABLAS / "comparativa_metricas_AG_vs_Base.csv", index=False, encoding="utf-8-sig"
    )
    df_pesos.to_csv(
        DIR_TABLAS / "pesos_variables_AG_E14D54.csv", index=False, encoding="utf-8-sig"
    )

    # Guardar parámetros óptimos en JSON para Script 03 (generación de mapas GIS)
    parametros_json = {
        "carta": "Santa Maria Zacatepec E14-D54",
        "umbral_optimo_theta": round(theta_opt, 6),
        "mejor_aptitud_cv": round(float(resultado["mejor_fitness"]), 6),
        "generaciones_ejecutadas": int(resultado["generaciones_ejecutadas"]),
        "variables": cols_variables,
        "seleccion_binaria_s": [int(v) for v in s_opt],
        "pesos_crudos_w": [round(float(v), 6) for v in w_opt],
        "pesos_normalizados_finales": [round(float(v), 6) for v in pesos_norm],
    }
    with open(DIR_TABLAS / "parametros_optimos_AG_E14D54.json", "w", encoding="utf-8") as f:
        json.dump(parametros_json, f, indent=4, ensure_ascii=False)

    generar_graficas_reporte(
        ag,
        cols_variables,
        s_opt,
        w_opt,
        y_test,
        scores_ag_test,
        scores_base_test,
        theta_opt,
    )

    print("\n" + "=" * 80)
    print("RESULTADOS DE OPTIMIZACIÓN EVOLUTIVA (CARTA E14-D54)")
    print("=" * 80)
    print(f"Umbral óptimo de decisión (theta*): {theta_opt:.4f}")
    print("\n--- SELECCIÓN Y PESOS DE VARIABLES ---")
    print(df_pesos.to_string(index=False))
    print("\n--- COMPARATIVA DE DESEMPEÑO (AG vs MODELO BASE) ---")
    print(df_metricas.to_string(index=False))
    print("\n[OK] Tablas y gráficas (300 dpi) exportadas en: 05_resultados_reporte/")


if __name__ == "__main__":
    ejecutar_optimizacion()