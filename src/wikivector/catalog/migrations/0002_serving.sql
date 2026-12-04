-- Phase 8 adds metadata only. Corpus bodies and vector arrays stay in artifacts.
CREATE TABLE serving_releases (
    release_id text PRIMARY KEY REFERENCES releases(release_id),
    serving_release_id text UNIQUE NOT NULL,
    record jsonb NOT NULL,
    artifact jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TRIGGER immutable_serving_release BEFORE UPDATE OR DELETE ON serving_releases
    FOR EACH ROW EXECUTE FUNCTION reject_immutable_change();

-- Reserve the caller's intent and resolved release before any encoder work.
-- A prepared artifact may be attached once. Retrying an interrupted submission
-- uses that exact artifact, even after an alias points at a newer release.
CREATE TABLE http_submissions (
    namespace text NOT NULL CHECK (namespace IN ('dev', 'prod')),
    idempotency_key text NOT NULL,
    request_sha256 text NOT NULL,
    request jsonb NOT NULL,
    release_id text NOT NULL REFERENCES serving_releases(release_id),
    prepared_query jsonb,
    prepared_artifact jsonb,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (namespace, idempotency_key),
    CHECK ((prepared_query IS NULL) = (prepared_artifact IS NULL))
);

CREATE FUNCTION guard_http_submission_update() RETURNS trigger LANGUAGE plpgsql AS $body$
BEGIN
    IF ROW(NEW.namespace, NEW.idempotency_key, NEW.request_sha256, NEW.request,
           NEW.release_id, NEW.created_at)
        IS DISTINCT FROM
       ROW(OLD.namespace, OLD.idempotency_key, OLD.request_sha256, OLD.request,
           OLD.release_id, OLD.created_at) THEN
        RAISE EXCEPTION 'HTTP submission inputs are immutable' USING ERRCODE = '55000';
    END IF;
    IF OLD.prepared_query IS NOT NULL AND
       ROW(NEW.prepared_query, NEW.prepared_artifact) IS DISTINCT FROM
       ROW(OLD.prepared_query, OLD.prepared_artifact) THEN
        RAISE EXCEPTION 'HTTP query vectors are already pinned' USING ERRCODE = '55000';
    END IF;
    RETURN NEW;
END
$body$;

CREATE TRIGGER immutable_http_submission_inputs BEFORE UPDATE ON http_submissions
    FOR EACH ROW EXECUTE FUNCTION guard_http_submission_update();
CREATE TRIGGER immutable_http_submission_delete BEFORE DELETE ON http_submissions
    FOR EACH ROW EXECUTE FUNCTION reject_immutable_change();
