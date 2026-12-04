CREATE SEQUENCE fencing_tokens AS bigint MINVALUE 1 NO CYCLE;

CREATE TABLE artifact_references (
    store_kind text NOT NULL CHECK (store_kind IN ('source', 'result')),
    path text NOT NULL,
    record jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (store_kind, path)
);

CREATE TABLE releases (
    release_id text PRIMARY KEY,
    record jsonb NOT NULL,
    artifact jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE policies (
    policy_id text NOT NULL,
    version integer NOT NULL CHECK (version > 0),
    record jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (policy_id, version)
);

CREATE TABLE active_releases (
    namespace text NOT NULL CHECK (namespace IN ('dev', 'prod')),
    label text NOT NULL,
    release_id text NOT NULL REFERENCES releases(release_id),
    generation bigint NOT NULL CHECK (generation > 0),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (namespace, label)
);

CREATE TABLE jobs (
    job_id text PRIMARY KEY,
    namespace text NOT NULL CHECK (namespace IN ('dev', 'prod')),
    idempotency_key text NOT NULL,
    request_sha256 text NOT NULL,
    request jsonb NOT NULL,
    release_id text NOT NULL REFERENCES releases(release_id),
    release_record jsonb NOT NULL,
    release_artifact jsonb NOT NULL,
    resolved_query jsonb NOT NULL,
    state text NOT NULL CHECK (state IN ('queued', 'running', 'paused', 'failed', 'cancelled', 'completed')),
    fencing_token bigint NOT NULL DEFAULT 0 CHECK (fencing_token >= 0),
    worker_id text,
    lease_expires_at timestamptz,
    heartbeat_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    attempt_count integer NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    resume_count integer NOT NULL DEFAULT 0 CHECK (resume_count >= 0),
    output jsonb,
    accepted_worker_id text,
    accepted_fencing_token bigint CHECK (accepted_fencing_token > 0),
    accepted_at timestamptz,
    error_code text,
    error_message text,
    UNIQUE (namespace, idempotency_key),
    CHECK ((state = 'running' AND worker_id IS NOT NULL AND lease_expires_at IS NOT NULL AND heartbeat_at IS NOT NULL AND fencing_token > 0)
        OR (state <> 'running' AND worker_id IS NULL AND lease_expires_at IS NULL AND heartbeat_at IS NULL)),
    CHECK ((state = 'completed' AND output IS NOT NULL AND accepted_worker_id IS NOT NULL AND accepted_fencing_token IS NOT NULL AND accepted_fencing_token = fencing_token AND accepted_at IS NOT NULL)
        OR (state <> 'completed' AND output IS NULL AND accepted_worker_id IS NULL AND accepted_fencing_token IS NULL AND accepted_at IS NULL))
);

CREATE INDEX jobs_claim ON jobs (namespace, created_at, job_id)
    WHERE state IN ('queued', 'running');

CREATE TABLE job_completions (
    job_id text PRIMARY KEY REFERENCES jobs(job_id),
    output jsonb NOT NULL,
    worker_id text NOT NULL,
    fencing_token bigint NOT NULL CHECK (fencing_token > 0),
    accepted_at timestamptz NOT NULL
);

CREATE FUNCTION reject_immutable_change() RETURNS trigger LANGUAGE plpgsql AS $body$
BEGIN
    RAISE EXCEPTION 'immutable catalog record cannot be changed' USING ERRCODE = '55000';
END
$body$;

CREATE TRIGGER immutable_artifact BEFORE UPDATE OR DELETE ON artifact_references
    FOR EACH ROW EXECUTE FUNCTION reject_immutable_change();
CREATE TRIGGER immutable_release BEFORE UPDATE OR DELETE ON releases
    FOR EACH ROW EXECUTE FUNCTION reject_immutable_change();
CREATE TRIGGER immutable_policy BEFORE UPDATE OR DELETE ON policies
    FOR EACH ROW EXECUTE FUNCTION reject_immutable_change();
CREATE TRIGGER immutable_completion BEFORE UPDATE OR DELETE ON job_completions
    FOR EACH ROW EXECUTE FUNCTION reject_immutable_change();
CREATE TRIGGER immutable_migration BEFORE UPDATE OR DELETE ON schema_migrations
    FOR EACH ROW EXECUTE FUNCTION reject_immutable_change();

CREATE FUNCTION guard_job_update() RETURNS trigger LANGUAGE plpgsql AS $body$
BEGIN
    IF ROW(NEW.job_id, NEW.namespace, NEW.idempotency_key, NEW.request_sha256,
           NEW.request, NEW.release_id, NEW.release_record, NEW.release_artifact,
           NEW.resolved_query, NEW.created_at)
        IS DISTINCT FROM
       ROW(OLD.job_id, OLD.namespace, OLD.idempotency_key, OLD.request_sha256,
           OLD.request, OLD.release_id, OLD.release_record, OLD.release_artifact,
           OLD.resolved_query, OLD.created_at) THEN
        RAISE EXCEPTION 'job inputs are immutable' USING ERRCODE = '55000';
    END IF;
    IF NEW.fencing_token < OLD.fencing_token THEN
        RAISE EXCEPTION 'fencing tokens cannot decrease' USING ERRCODE = '55000';
    END IF;
    IF OLD.state = 'completed' AND NEW IS DISTINCT FROM OLD THEN
        RAISE EXCEPTION 'completed job is immutable' USING ERRCODE = '55000';
    END IF;
    RETURN NEW;
END
$body$;

CREATE TRIGGER immutable_job_inputs BEFORE UPDATE ON jobs
    FOR EACH ROW EXECUTE FUNCTION guard_job_update();
