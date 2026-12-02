# Production system design

The assessment implementation is a single-process FastAPI service with a local CPU model, one active request, temporary upload storage, and a synchronous response. The sections below describe a production design for multi-user workloads.

## 1. Concurrent uploads

Authenticate the requester, derive the tenant from the authenticated identity, and enforce tenant-specific quotas for pending jobs, file size, and upload rate. Create a job and issue a short-lived signed URL for a single private object key. The client uploads directly to object storage so slow or interrupted transfers consume minimal API capacity. Give multipart upload sessions an expiry and clean up abandoned parts.

Verify that the object belongs to the job, check its size and checksum, and enqueue only after upload completion. Keep the queue bounded with separate admission quotas for large jobs. Return `429` for a tenant over quota and `503` when the service is temporarily saturated. Worker pools claim jobs independently of API instances. Size pools using measured CPU, memory, recording duration, and queue age. Preserve the decode-time duration limit in each worker.

## 2. Audio and transcript storage

Store recordings and large transcript files in private object storage with encryption in transit and at rest. Generate object keys on the server, scope them by tenant and job, and grant direct access only through short-lived authorized URLs. Keep source audio and transcripts under explicit retention policies so expired uploads, results, and partial outputs are removed.

Use PostgreSQL for tenant and job IDs, object keys and checksums, status, attempts, lease state, model revision, timestamps, and sanitized error codes. Small transcripts can live in a JSONB field. Larger results can be stored as a transcript object containing ordered timestamped segments. Authorize every status and result read against the tenant. Track operational metadata separately from private audio and text.

## 3. Retry and failure recovery

Use an idempotency key scoped to the tenant and request fingerprint. Record the transition to queued and an outbox entry in one database transaction, then deliver the outbox entry to a durable queue. Assume delivery can repeat. Workers acquire a lease with an attempt token, heartbeat during processing, and only publish results if the attempt still owns the lease. Expired leases allow another worker to recover work after a crash.

Retry transient failures such as temporary storage or worker outages with capped exponential backoff and jitter. Treat invalid audio, exceeded limits, and permanent authorization failures as terminal. Bound retry attempts and send exhausted jobs to a dead-letter queue with an operator-visible sanitized reason. Make the result write idempotent by job and attempt, and mark success only after the result is durable. Clean up abandoned attempt outputs and local temporary files.

## 4. API exposure and operations

Use HTTPS and tenant-scoped authentication. `POST /v1/jobs` creates an upload reservation. `POST /v1/jobs/{id}/submit` verifies the upload, schedules transcription, and returns `202 Accepted` with a job ID and a `Location` header. `GET /v1/jobs/{id}` reports state, and `GET /v1/jobs/{id}/transcript` returns the timestamped result or a short-lived authorized download. An idempotency key lets clients recover safely when an HTTP response is lost.

Monitor upload errors, queue depth and age, per-tenant saturation, worker CPU and RSS, latency by audio duration, retries, dead-letter counts, and success rate. Correlate requests and attempts with job IDs while excluding recording contents, transcripts, and signed URLs from logs. Use the measurements to decide when workers should scale and when clients should receive backpressure.
