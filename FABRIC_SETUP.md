⚠️ Le connecteur ne fonctionne QUE sur un compute Azure ML
   avec Managed Identity activée. Aucun test local possible.

Flux :
  Azure ML Compute
    → ManagedIdentityCredential (aucun secret)
    → Token OAuth2
    → OneLake ABFS (abfss://...)
    → DeltaTable → pandas DataFrame
    → enrich_rcu_sensors() / enrich_meteo()

Étape 1 — Activer la Managed Identity sur le compute Azure ML
  Azure ML Studio → Compute → ton compute → Identity
  → System-assigned managed identity → ON → Save
  → Note l'Object (principal) ID

Étape 2 — Donner accès dans Fabric
  app.fabric.microsoft.com → Workspace → Paramètres → Accès
  → Ajouter la MI via son Object ID → rôle Viewer

Étape 3 — Récupérer l'URL ABFS
  Fabric → Lakehouse → clic droit Tables → Propriétés
  Format : abfss://<WORKSPACE_ID>@onelake.dfs.fabric.microsoft.com

Étape 4 — Configurer FABRIC_CONFIG dans fabric_connector.py
  "onelake_url"    → URL copiée à l'étape 3
  "lakehouse_name" → nom exact du Lakehouse
  "tables"         → noms exacts visibles dans Fabric → Tables

Étape 5 — Intégrer dans data_preprocessing.py
  from fabric_connector import FabricConnector, enrich_rcu_sensors, enrich_meteo
  connector = FabricConnector()
  df_rcu    = enrich_rcu_sensors(DATA_RCU_PATH, connector)
  df_meteo  = enrich_meteo(METEO_FILES, connector)

Checklist finale :
  ☐ Managed Identity activée (étape 1)
  ☐ Object ID ajouté dans Fabric (étape 2)
  ☐ URL ABFS copiée (étape 3)
  ☐ FABRIC_CONFIG mis à jour (étape 4)
  ☐ data_preprocessing.py mis à jour (étape 5)
  ☐ conda.yaml déployé sur Azure ML
  ☐ Job soumis → logs vérifiés