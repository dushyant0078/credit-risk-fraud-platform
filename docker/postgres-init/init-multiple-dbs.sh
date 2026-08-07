#!/bin/bash
# The official postgres image only auto-creates ONE database (via
# POSTGRES_DB). This script — mounted into /docker-entrypoint-initdb.d/,
# which postgres executes automatically on first container init — is what
# actually makes POSTGRES_MULTIPLE_DATABASES do anything. Without it, the
# "mlflow" database referenced in the MLflow server's --backend-store-uri
# never gets created and the server fails to connect on startup.
set -e
set -u

function create_database() {
    local database=$1
    echo "Creating database '$database'"
    psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<-EOSQL
        CREATE DATABASE $database;
EOSQL
}

if [ -n "${POSTGRES_MULTIPLE_DATABASES:-}" ]; then
    echo "Multiple database creation requested: $POSTGRES_MULTIPLE_DATABASES"
    for db in $(echo "$POSTGRES_MULTIPLE_DATABASES" | tr ',' ' '); do
        create_database "$db"
    done
    echo "Multiple databases created"
fi
