# ============================================================
# submit_job.py — Projet RCU
# Point d'entrée : main.py (inférence SAC)
# Auth           : ManagedIdentityCredential
# MLflow         : activé → métriques dans Azure ML Studio
# ============================================================

import argparse
import logging
from datetime import datetime

from azure.ai.ml import MLClient, command
from azure.ai.ml.entities import JobResourceConfiguration
from azure.identity import ManagedIdentityCredential

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION — 3 valeurs à renseigner
# ============================================================

AZURE_CONFIG = {
    "subscription_id": "<SUBSCRIPTION_ID>",   # Portail Azure → Abonnements
    "resource_group":  "<RESOURCE_GROUP>",    # Groupe de ressources du workspace
    "workspace_name":  "<WORKSPACE_NAME>",    # Nom du workspace Azure ML
}

ENV_NAME        = "rcu-azureml-env"           # name: dans conda.yaml
ENV_VERSION     = "1"
EXPERIMENT_NAME = "rcu-inference-sac"         # nom dans Azure ML Studio


# ============================================================
# CONNEXION
# ============================================================

def get_ml_client() -> MLClient:
    try:
        credential = ManagedIdentityCredential()
        return MLClient(
            credential=credential,
            subscription_id=AZURE_CONFIG["subscription_id"],
            resource_group_name=AZURE_CONFIG["resource_group"],
            workspace_name=AZURE_CONFIG["workspace_name"],
        )
    except Exception as e:
        raise EnvironmentError(
            "Impossible de se connecter au workspace Azure ML. "
            "Vérifiez que ce script tourne sur un compute Azure ML "
            f"avec Managed Identity activée. Détail : {e}"
        )


# ============================================================
# CONSTRUCTION DU JOB
# ============================================================

def build_job(compute_type: str, compute_name: str):
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    display_name = f"rcu-inference-{timestamp}"
    environment  = f"{ENV_NAME}:{ENV_VERSION}"

    # Compute Cluster → on précise instance_count
    # Compute Instance → resources=None (machine fixe)
    resources = JobResourceConfiguration(instance_count=1) \
                if compute_type == "cluster" else None

    return command(
        command="python main.py",
        code=".",                           # envoie tout le répertoire courant
        environment=environment,
        compute=compute_name,
        resources=resources,
        display_name=display_name,
        experiment_name=EXPERIMENT_NAME,
        environment_variables={
            "MLFLOW_TRACKING_URI":    "azureml://",
            "MLFLOW_EXPERIMENT_NAME": EXPERIMENT_NAME,
            "AZUREML_ARTIFACTS_DEFAULT_DATASTORE": "workspaceartifactstore",
        },
        description=(
            "Job d'inférence SAC — Réseau de Chaleur Urbain. "
            "Enrichissement Fabric via Managed Identity."
        ),
    )


# ============================================================
# SOUMISSION
# ============================================================

def submit(compute_type: str, compute_name: str):
    client    = get_ml_client()
    job       = build_job(compute_type, compute_name)
    submitted = client.jobs.create_or_update(job)

    logger.info("=" * 60)
    logger.info(f"✅ Job soumis !")
    logger.info(f"   Nom    : {submitted.name}")
    logger.info(f"   Statut : {submitted.status}")
    logger.info(f"   URL    : {submitted.studio_url}")
    logger.info("=" * 60)
    return submitted


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compute-type", choices=["cluster", "instance"], required=True)
    parser.add_argument("--compute-name", required=True)
    args = parser.parse_args()
    submit(args.compute_type, args.compute_name)