# Dataset Centre integration

## Dataset API

All dataset routes are under `/api/v1/datasets` and require the server-managed AXIS session cookie. Upload and delete also require the CSRF token in `X-CSRF-Token`.

- `POST /api/v1/datasets` — multipart upload with one `file` field. CSV and XLSX only; the configured maximum is `DATASET_MAX_FILE_SIZE_BYTES` (25 MiB by default).
- `GET /api/v1/datasets?offset=0&limit=20&search=&file_format=` — current-user catalogue, paginated and filterable.
- `GET /api/v1/datasets/{dataset_id}` — owned metadata and detected columns.
- `GET /api/v1/datasets/{dataset_id}/preview?offset=0&limit=50` — bounded row preview.
- `GET /api/v1/datasets/{dataset_id}/profile` — existing AXIS dataset profiler output.
- `DELETE /api/v1/datasets/{dataset_id}` — removes the owned record and stored file.

Files use generated storage names under `DATASET_STORAGE_DIR`; the original client filename is display metadata only. The database stores ownership, format, size, shape, status, and creation time. It does not store a client-provided path.

## Workflow integration boundary

The current chat contract accepts a message and optional conversation session ID. It does not accept a dataset ID, and the LangGraph ingestion node reads a `dataset_reference` from its initial state. Dataset Centre therefore does not pass file paths or IDs into chat.

To use managed datasets in LangGraph, add a server-side workflow input contract that accepts a dataset ID, resolves it with the authenticated owner, and loads it from the configured dataset store. The graph should receive a validated DataFrame or an internal resolved reference created by that service. The client must never choose a filesystem path. That integration is intentionally separate from dataset CRUD.

## Deployment

Set `DATASET_STORAGE_DIR` to a persistent private directory writable by the backend process. Back up dataset files alongside the database, and apply the Alembic migration before starting the updated application.
