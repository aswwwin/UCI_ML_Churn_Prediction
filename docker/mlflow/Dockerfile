FROM ghcr.io/mlflow/mlflow:v2.16.2
# The base image ships MLflow only; add the Postgres driver (backend store)
# and boto3 (S3/MinIO artifact store).
RUN pip install --no-cache-dir psycopg2-binary==2.9.9 boto3==1.35.36
