.PHONY: up down logs schema ingest etl psql reset

up:            ## start postgres + minio + mlflow
	docker compose up -d --build

down:
	docker compose down

reset:         ## nuke volumes and start clean
	docker compose down -v && docker compose up -d --build

logs:
	docker compose logs -f

schema:        ## create raw / stg / mart tables
	docker compose exec -T postgres psql -U $${POSTGRES_USER} -d $${POSTGRES_DB} < sql/01_schema.sql

ingest:        ## data/online_retail_II.xlsx -> MinIO
	python -m src.ingest.to_minio

etl:           ## MinIO -> Postgres raw + stg
	python -m src.etl.minio_to_postgres

psql:
	docker compose exec postgres psql -U $${POSTGRES_USER} -d $${POSTGRES_DB}
