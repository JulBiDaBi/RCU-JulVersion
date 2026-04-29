# ============================================================
# fabric_connector.py
# Projet  : RCU (Réseau de Chaleur Urbain)
# Auth    : ManagedIdentityCredential (Azure ML compute uniquement)
# ⚠️  Ne fonctionne QUE sur un compute Azure ML
#     avec System-assigned Managed Identity activée.
# ============================================================

import logging
import pandas as pd
import pyarrow as pa
from azure.identity import ManagedIdentityCredential
from deltalake import DeltaTable

logger = logging.getLogger(__name__)

FABRIC_CONFIG = {
    "onelake_url": "abfss://<WORKSPACE_ID>@onelake.dfs.fabric.microsoft.com",
    "lakehouse_name": "<LAKEHOUSE_NAME>",
    "tables": {
        "rcu_sensors": "Tables/rcu_1a_all_sensors",
        "meteo_2024":  "Tables/meteo_lemans_2024",
        "meteo_2025":  "Tables/meteo_lemans_2025",
    },
}


class FabricConnector:

    def __init__(self, config: dict = None):
        self.config = config or FABRIC_CONFIG
        self._storage_options = None

    def _get_storage_options(self) -> dict:
        """
        ManagedIdentityCredential directement (vs DefaultAzureCredential) :
        - Pas de tentatives inutiles (CLI, VS Code, env vars)
        - Timeout court si hors Azure ML
        - Message d'erreur immédiatement compréhensible
        """
        if self._storage_options is None:
            try:
                credential = ManagedIdentityCredential()
                token = credential.get_token("https://storage.azure.com/.default")
                self._storage_options = {
                    "bearer_token": token.token,
                    "use_fabric_endpoint": True,
                }
                logger.info("Token Managed Identity acquis avec succès")
            except Exception as e:
                raise EnvironmentError(
                    "Impossible d'acquérir la Managed Identity. "
                    "Vérifiez que ce code s'exécute sur un compute Azure ML "
                    "avec System-assigned Managed Identity activée. "
                    f"Détail : {e}"
                )
        return self._storage_options

    def _build_table_path(self, table_key: str) -> str:
        tables = self.config["tables"]
        if table_key not in tables:
            raise KeyError(f"Table '{table_key}' inconnue. Disponibles : {list(tables.keys())}")
        return f"{self.config['onelake_url'].rstrip('/')}/{self.config['lakehouse_name']}/{tables[table_key]}"

    def read_table(
        self,
        table_key: str,
        columns: list[str] | None = None,
        filters: list | None = None,
        as_pandas: bool = True,
    ) -> pd.DataFrame | pa.Table:
        path        = self._build_table_path(table_key)
        opts        = self._get_storage_options()
        dt          = DeltaTable(path, storage_options=opts)
        arrow_table = dt.to_pyarrow_table(columns=columns, filters=filters)
        logger.info(f"'{table_key}' : {arrow_table.num_rows} lignes × {arrow_table.num_columns} colonnes")
        return arrow_table.to_pandas() if as_pandas else arrow_table

    def get_table_schema(self, table_key: str) -> pa.Schema:
        return DeltaTable(self._build_table_path(table_key), storage_options=self._get_storage_options()).schema().to_pyarrow()

    def list_versions(self, table_key: str) -> list[dict]:
        return DeltaTable(self._build_table_path(table_key), storage_options=self._get_storage_options()).history()


def enrich_rcu_sensors(local_path: str, connector: FabricConnector, date_col: str = "timestamp") -> pd.DataFrame:
    df_local  = pd.read_parquet(local_path)
    df_fabric = connector.read_table("rcu_sensors")
    return (pd.concat([df_local, df_fabric], ignore_index=True)
              .drop_duplicates(subset=[date_col])
              .sort_values(date_col)
              .reset_index(drop=True))


def enrich_meteo(local_files: list[str], connector: FabricConnector, date_col: str = "timestamp") -> pd.DataFrame:
    df_local = pd.concat([pd.read_csv(f) for f in local_files], ignore_index=True)
    parts    = []
    for key in ["meteo_2024", "meteo_2025"]:
        try:
            parts.append(connector.read_table(key))
        except Exception as e:
            logger.warning(f"Table '{key}' ignorée : {e}")
    if parts:
        return (pd.concat([df_local, *parts], ignore_index=True)
                  .drop_duplicates(subset=[date_col])
                  .sort_values(date_col)
                  .reset_index(drop=True))
    return df_local.sort_values(date_col).reset_index(drop=True)