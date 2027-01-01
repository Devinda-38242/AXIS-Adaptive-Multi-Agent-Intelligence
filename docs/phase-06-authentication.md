# AXIS Phase 06 authentication

## Architecture

The FastAPI API owns account identity. Registration and login accept email and password, hash passwords with Argon2, and issue an opaque `axis_session` HttpOnly cookie. Only a SHA-256 digest of the random session token is stored in PostgreSQL. Sessions expire after `AUTH_SESSION_TTL_HOURS` (12 hours by default); logout deletes the current server-side session. The frontend restores the account with `/api/v1/auth/me` after obtaining a CSRF token. It does not put credentials, session tokens, or user IDs in browser storage.

Cookie-authenticated writes use a signed double-submit CSRF token in the `axis_csrf` cookie and `X-CSRF-Token` request header. Cookies are host-only, `SameSite=Lax`; `Secure` is configurable. All browser traffic should use a same-origin reverse proxy in production. The reverse proxy should rate limit registration and login. Configure trusted HTTPS termination before enabling production settings.

## Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/v1/auth/csrf` | Issue a CSRF token for browser mutations |
| POST | `/api/v1/auth/register` | Validate details, create account, establish session |
| POST | `/api/v1/auth/login` | Establish a session using email and password |
| GET | `/api/v1/auth/me` | Restore the profile from the validated session |
| POST | `/api/v1/auth/logout` | Revoke the current server session |
| GET | `/api/v1/conversations` | List up to 100 conversations owned by the session user |
| GET | `/api/v1/conversations/{session_id}/messages` | Read messages for an owned conversation |
| POST | `/api/v1/chat` | Execute AXIS chat as the session user (CSRF required) |
| GET | `/api/v1/workflows/{workflow_id}` | Read owned workflow details |
| GET | `/api/v1/workflows/{workflow_id}/status` | Read owned workflow status |
| POST | `/api/v1/workflows/{workflow_id}/resume` | Resume an owned eligible workflow (CSRF required) |

The chat request no longer accepts `user_id`; ownership comes from the validated server session. Workflow routes likewise ignore no browser-supplied identity because they accept none. Conversation messages inherit ownership through their conversation. Memory and workflow operations receive the authenticated account ID from the route layer.

## Database migration and existing data

Apply migrations with `cd backend` then `alembic upgrade head`. Revision `c82d90aab431` only adds `auth_users` and `auth_sessions`; it neither drops nor rewrites existing tables. Existing conversation, memory, and workflow owner strings are not assigned to new accounts. That preserves historical records and prevents an account from claiming development data. Those legacy records remain inaccessible through account-scoped APIs unless a separately reviewed, explicit data migration is designed. No migration runs automatically when FastAPI starts.

## Configuration

The frontend uses same-origin relative API paths by default. For a separate frontend/API origin, set the exact Vite variable below and configure credentialed CORS plus cookie domain/origin policy at the backend and deployment proxy; same-origin routing is the supported deployment path today.

```env
VITE_API_BASE_URL=
```

Backend settings:

```env
AUTH_SESSION_TTL_HOURS=12
AUTH_COOKIE_SECURE=True
AUTH_CSRF_SECRET=<unique random secret, at least 32 bytes>
```

Keep the CSRF secret and database credentials only in the backend deployment environment. `AUTH_COOKIE_SECURE=False` is for local HTTP development. Production config validation rejects insecure cookies or a short/missing CSRF secret. Use the existing Vite proxy for local development (`npm run dev`) and start FastAPI using the project backend instructions. Run `alembic upgrade head` before serving the new auth routes.

## Frontend behavior

`AuthProvider` restores a session and retains profile/CSRF state in React memory only. `ProtectedLayout` gates the dashboard and modules. The entry page links to login and registration, while authenticated users are sent to the dashboard. The topbar displays the server profile and calls the logout route. TanStack Query loads owner-scoped conversation lists and history, and invalidates the list after chat succeeds. Workflow recovery is offered only when the backend status says it is resumable.

## Limitations and next work

- There is no password reset, email verification, MFA, account deletion, or session management screen. The UI does not imply otherwise.
- Authentication uses the application's existing user ID columns for new records. Existing development IDs are intentionally not mapped to accounts.
- Dataset upload/catalogue, analytics, prediction, visualization, reports, and memory management still lack dedicated API contracts; their screens remain existing workspace placeholders.
- Login and registration require deployment-level rate limiting. Use the same-origin proxy to enforce per-IP and per-account attempt limits.
- For all 11 workspaces, new endpoints must depend on the authenticated user and scope every read, write, export, and recovery query to that identity. Never accept browser `user_id` as authorization.
