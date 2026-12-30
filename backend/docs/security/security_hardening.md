# AXIS security hardening

This note describes the focused protections added to the FastAPI backend. They
reduce accidental cross-session access and unsafe handling of local ingestion
and internal failures; they do not establish user identity.

## Conversation ownership

New conversations store a nullable `user_id` (maximum 100 characters) and an
index. Chat creation records the request's `user_id`, and subsequent access to
that session must match the stored value. A mismatch, or a request for a
historical conversation whose owner is still unknown, is returned as
`404 Conversation not found` without appending messages or creating a workflow.
Concurrent creation of the same session recovers by loading the row inserted by
the other request, and still checks its owner.

The migration does not backfill historical conversations. They remain intact
with `user_id = NULL`; chat will not claim them based on the next request.
Internal service callers can omit `user_id` only to retrieve ownerless legacy
rows. Access to owned sessions requires an explicit matching `user_id`, and
callers that serve requests must always pass it.

**`user_id` is supplied by the client and is not authentication.** A client that
can impersonate another user's identifier can still cross that boundary.
Real authentication and deriving the owner from a verified identity are
required to protect against that threat.

## File ingestion

Dataset ingestion supports CSV and XLSX; document ingestion supports PDF,
DOCX, TXT, and Markdown. Inputs must exist, be regular files, use a supported
extension, and be within the configured maximum before the parser reads them.
Parser failures are returned as stable validation errors. File metadata keeps
the `file_path` field for compatibility, but its value is only the basename;
local absolute paths and parser exception text are not returned in ingestion
metadata or dataset workflow error state.

Settings are byte counts and can be overridden in `.env` or the process
environment:

- `DATASET_MAX_FILE_SIZE_BYTES`: default 26,214,400 bytes (25 MiB); allowed
  range 1 MiB–100 MiB.
- `DOCUMENT_MAX_FILE_SIZE_BYTES`: default 10,485,760 bytes (10 MiB); allowed
  range 1 MiB–50 MiB.

These are size and parser safeguards, not MIME validation or a sandbox for
untrusted parser inputs. AXIS continues to accept local paths for the existing
local backend workflow; no ingestion directory restriction is imposed.

## Errors, workflow state, and logs

Chat and workflow API error responses use stable, user-safe messages rather
than raw internal exception text. Workflow detail responses omit arbitrary
history `detail` strings and derive a generic `last_error` message while
retaining `last_error_type`, stage, event, and status diagnostics. New workflow
transitions persist error categories rather than exception messages. Recursive
workflow input sanitization removes common sensitive-key names, including
inside lists and nested objects.

Application logs for request, parser, database, retry, and recovery failures
record exception type and relevant workflow stage/identifiers, not exception
messages, prompts, document contents, API keys, passwords, authorization
headers, or tokens. Workflow input still retains user request and conversation
text for existing recovery behavior; key-based filtering cannot recognize
secrets embedded in free-form text. Operators should protect workflow and
conversation storage and logs accordingly.

## Configuration and database setup

`DEBUG` defaults to `False`; set `DEBUG=True` explicitly for local development
when detailed framework diagnostics are needed. The placeholder
`DATABASE_URL` in the example configuration is for local development only.
Set `DATABASE_URL` to the deployment's private PostgreSQL connection URL in
the process environment or a protected `.env` file. Production configuration
rejects the shipped placeholder. Do not commit credentials or expose `.env`.
No Gemini key is required to import settings or run unit tests.

## Migration

From `backend`, apply the migration with:

```powershell
alembic upgrade head
```

The new revision is `bd71c8a4e209`, with parent `a4b9d1c7e325`. It adds a
nullable indexed column and does not change existing rows. To reverse only this
revision (when it is the current head), use:

```powershell
alembic downgrade a4b9d1c7e325
```

Back up the database and coordinate migrations with deployment operations.
The application does not apply migrations automatically.

## Automated regression coverage

Run the security-specific tests from `backend` with:

```powershell
python -m pytest app/security -q
```

The suite uses isolated SQLite databases and temporary files. It covers
conversation owner matching and reassignment rejection, duplicate session
creation, migration preservation of legacy rows, chat isolation, workflow
ownership and response redaction, nested sensitive workflow keys, file size
and format validation, malformed parser inputs, safe metadata and workflow
errors, logging redaction, and configuration defaults/overrides/bounds. It does
not make live Gemini calls or use production credentials.

## Known limitations

- Client-supplied identifiers are not verified identity. This is not a
  substitute for authentication or authorization derived from authenticated
  principals.
- Legacy conversations remain ownerless and cannot be reused through chat
  until an operator establishes a trustworthy ownership policy.
- File-size limits do not eliminate parser vulnerabilities, decompression
  expansion, or denial-of-service risk from all malformed inputs.
- Secret-key filtering is structural; secrets pasted into ordinary user text
  cannot be reliably detected without changing the existing recovery and
  conversation behavior.
