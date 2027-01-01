# Phase 06, Stage 02: Frontend–Backend Integration

## Architecture

Frontend API calls use the shared Axios client in `frontend/src/api/client.ts`. It applies JSON headers, a 15 second default timeout, cancellation support, and sanitized network, timeout, and HTTP error messages. Long-running chat and recovery requests use a two minute timeout and are never automatically retried. Services validate response objects and own endpoint paths; TanStack Query hooks share cache keys and separate reads from mutations.

## Configuration and startup

Set `VITE_API_BASE_URL` to the backend origin (without `/api/v1`), for example `http://127.0.0.1:8000`. With it unset, the frontend uses the Vite development proxy for `/health` and `/api`, targeting the backend's default local port 8000.

Start the backend using the repository's backend setup instructions, then run `npm run dev` from `frontend/`. The backend health endpoint confirms that the API responds; it does not report the health of PostgreSQL, Qdrant, or Gemini. Production deployments must serve the frontend and backend under one origin or configure backend CORS and set the API origin appropriately.

## Endpoint mapping

| Frontend operation | Backend endpoint | Contract |
| --- | --- | --- |
| Health query | `GET /health` | `status`, `application`, `environment` |
| Chat mutation | `POST /api/v1/chat` | `message`, `user_id`, optional `session_id`; returns response and session/workflow/thread metadata |
| Workflow details | `GET /api/v1/workflows/{workflow_id}?user_id=...` | `WorkflowDetailResponse` |
| Workflow status | `GET /api/v1/workflows/{workflow_id}/status?user_id=...` | `WorkflowStatusResponse` |
| Workflow recovery | `POST /api/v1/workflows/{workflow_id}/resume` | `{ user_id }` to `WorkflowResumeResponse` |

Workflow reads and recovery retain backend ownership checks. The recovery action only renders when the latest status response has `resumable: true`. Status polling is limited to workflows the backend reports as pending, running, or retrying. There is no workflow list or history endpoint; the Workflow Studio requires an ID returned by chat.

## Frontend services and query behavior

`api/health.ts`, `api/chat.ts`, and `api/workflows.ts` use the common client. `useBackendHealth` is mounted once above the route tree and shares one health query across the shell and dashboard, polling every 30 seconds. `useChat` is a mutation to avoid duplicate automatic executions. Workflow status/details use keyed queries, and a successful recovery invalidates the relevant workflow cache.

The AI Workspace retains its session ID for the mounted conversation and displays actual returned workflow metadata. The local development user ID is `axis-local-development-user`; it only associates conversations and memories. It is not authentication or authorization.

## Backend gaps for future workspaces

The current REST API does not provide dataset upload/catalogue, analytics, prediction, visualization export, research history, report generation/download, memory management, monitoring telemetry, workflow listing, or workflow history endpoints. Chat can route requests through the agent graph, but dedicated workspace interactions need explicit backend contracts. No synthetic responses or telemetry are added by this integration.

Suggested next contracts: authenticated dataset upload/list/detail; typed analytics and prediction requests/results; visualization artifact retrieval; research and report jobs with status and download URLs; memory CRUD; workflow list/history filters; and monitoring summary/time-series endpoints. Define ownership, pagination, validation, and error schemas with each contract.
