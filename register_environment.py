# ============================================================
# register_environment.py — Projet RCU
# Usage   : Enregistrer conda.yaml comme Environment Azure ML
#           réutilisable — à lancer UNE SEULE FOIS depuis
#           un terminal Azure ML Studio.
# Auth    : ManagedIdentityCredential
# ============================================================

import argparse
import logging
from pathlib import Path

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Environment
from azure.identity import ManagedIdentityCredential

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION — mêmes valeurs que dans submit_job.py
# ============================================================

AZURE_CONFIG = {
    "subscription_id": "<SUBSCRIPTION_ID>",
    "resource_group":  "<RESOURCE_GROUP>",
    "workspace_name":  "<WORKSPACE_NAME>",
}

ENV_NAME        = "rcu-azureml-env"   # doit correspondre à submit_job.py
ENV_VERSION     = "1"
CONDA_FILE_PATH = "conda.yaml"
BASE_IMAGE      = "mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04"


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
            "Impossible de se connecter. Vérifiez que ce script tourne "
            f"sur un compute Azure ML avec Managed Identity activée. Détail : {e}"
        )


def register_environment(bump_version: bool = False):
    conda_path = Path(CONDA_FILE_PATH)
    if not conda_path.exists():
        raise FileNotFoundError(
            f"'{CONDA_FILE_PATH}' introuvable. "
            "Lancez ce script depuis la racine du projet RCU."
        )

    client  = get_ml_client()
    version = ENV_VERSION

    if bump_version:
        try:
            existing = client.environments.get(ENV_NAME, label="latest")
            version  = str(int(existing.version) + 1)
            logger.info(f"Version incrémentée : {existing.version} → {version}")
        except Exception:
            version = "1"

    env = Environment(
        name=ENV_NAME,
        version=version,
        description=(
            "Environnement RCU — SAC + Fabric Delta Lake. "
            "Python 3.13, gymnasium, pyarrow>=24, deltalake, adlfs."
        ),
        conda_file=str(conda_path),
        image=BASE_IMAGE,
        tags={
            "projet": "RCU",
            "python": "3.13",
            "rl":     "stable-baselines3",
            "fabric": "deltalake+adlfs",
        },
    )

    registered = client.environments.create_or_update(env)

    logger.info("=" * 60)
    logger.info("✅ Environnement enregistré !")
    logger.info(f"   Nom     : {registered.name}")
    logger.info(f"   Version : {registered.version}")
    logger.info(f"   Id      : {registered.id}")
    logger.info("")
    logger.info("👉 Dans submit_job.py, vérifiez :")
    logger.info(f'   ENV_NAME    = "{registered.name}"')
    logger.info(f'   ENV_VERSION = "{registered.version}"')
    logger.info("=" * 60)
    return registered


def check_environment():
    """Liste les versions enregistrées sans rien modifier."""
    client = get_ml_client()
    for env in client.environments.list(name=ENV_NAME):
        logger.info(f"  v{env.version} — {env.id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bump-version", action="store_true",
                        help="Incrémente la version (après modif de conda.yaml)")
    parser.add_argument("--check", action="store_true",
                        help="Liste les versions sans rien enregistrer")
    args = parser.parse_args()

    if args.check:
        check_environment()
    else:
        register_environment(bump_version=args.bump_version)