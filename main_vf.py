# ============================================================
# main.py — Projet RCU (Réseau de Chaleur Urbain)
# Pipeline d'inférence SAC + tracking MLflow Azure ML
# ============================================================

import glob
import mlflow
from data_preprocessing import main as preprocess_main
from inference import run_inference
from metrics import calculate_metrics
from visualization import plot_demand_vs_allocations, plot_costs_analysis

# MLFLOW_TRACKING_URI et MLFLOW_EXPERIMENT_NAME sont injectés
# automatiquement par submit_job.py — aucune config manuelle ici.

if __name__ == "__main__":

    with mlflow.start_run():

        # --------------------------------------------------
        # 1. PRÉTRAITEMENT
        # --------------------------------------------------
        print("Prétraitement des données...")
        features = preprocess_main()

        # --------------------------------------------------
        # 2. INFÉRENCE
        # --------------------------------------------------
        print("Chargement du modèle et inférence...")
        df_test, results = run_inference()

        mlflow.log_metric("n_samples", len(df_test))

        # --------------------------------------------------
        # 3. MÉTRIQUES — branchées sur calculate_metrics()
        # --------------------------------------------------
        print("Calcul des métriques...")
        metrics = calculate_metrics(df_test, results)

        print("Métriques calculées :")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

        # ── Coûts énergétiques ────────────────────────────
        mlflow.log_metric("cost_metier_total_MWelec", metrics["total_metier_cost"])
        mlflow.log_metric("cost_ia_total_MWelec",     metrics["total_ia_cost"])
        mlflow.log_metric("cost_difference_MWelec",   metrics["cost_difference"])
        mlflow.log_metric("cost_improvement_pct",     metrics["cost_improvement_pct"])

        # ── Satisfaction de la demande ─────────────────────
        mlflow.log_metric("satisfaction_bdh",         metrics["satisfaction_bdh"])
        mlflow.log_metric("satisfaction_all",         metrics["satisfaction_all"])
        mlflow.log_metric("satisfaction_moyenne",
                          (metrics["satisfaction_bdh"] + metrics["satisfaction_all"]) / 2)

        # ── Contraintes & score composite ─────────────────
        mlflow.log_metric("constraint_violations",    metrics["constraint_violations"])
        mlflow.log_metric("score_composite",          metrics["score_composite"])

        # ── Allocations moyennes par source ───────────────
        mlflow.log_metric("alloc_mean_eco_bdh",   results["eco_powers_bdh"].mean())
        mlflow.log_metric("alloc_mean_steam_bdh", results["steam_powers_bdh"].mean())
        mlflow.log_metric("alloc_mean_pac_bdh",   results["pac_powers_bdh"].mean())
        mlflow.log_metric("alloc_mean_eco_all",   results["eco_powers_all"].mean())
        mlflow.log_metric("alloc_mean_steam_all", results["steam_powers_all"].mean())

        # --------------------------------------------------
        # 4. VISUALISATIONS — loguées comme artefacts MLflow
        # --------------------------------------------------
        print("Visualisation des allocations...")
        plot_demand_vs_allocations(df_test, results)

        print("Visualisation des coûts...")
        plot_costs_analysis(df_test, results)

        for png in glob.glob("*.png"):
            mlflow.log_artifact(png)
            print(f"  Artefact logué : {png}")

        # --------------------------------------------------
        # 5. PARAMÈTRES DU MODÈLE — traçabilité complète
        # --------------------------------------------------
        from config import MODEL_PARAMS, MODEL_PATH
        mlflow.log_params({
            "model_path":    MODEL_PATH,
            "learning_rate": MODEL_PARAMS["learning_rate"],
            "ent_coef":      MODEL_PARAMS["ent_coef"],
            "gamma":         MODEL_PARAMS["gamma"],
            "tau":           MODEL_PARAMS["tau"],
        })

        print("Pipeline d'inférence terminé.")
        print(f"Run MLflow : {mlflow.active_run().info.run_id}")