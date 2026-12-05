"""Small REST adapter for a disposable, validated index over canonical artifacts.

Qdrant normalizes vectors for Cosine on upload. The original little-endian
float32 bytes and authoritative exhaustive selection stay in the artifact store.
Retrieved coordinates are checked against normalization of those original bytes
under the named comparison policy; it is never a threshold-membership epsilon.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from typing import Any, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
import numpy.typing as npt

from wikivector.filters import FIELD_TYPES, FilterSpec, matches_filter, to_qdrant_filter
from wikivector.identity import canonical_json
from wikivector.index.corpus import CommittedCorpus, CorpusPoint
from wikivector.index.records import (
    AnnHit,
    IndexSpecification,
    QdrantValidation,
    collection_name,
)
from wikivector.protocols import validate_encoder_output
from wikivector.resources import runtime_limits

MAX_RESPONSE_BYTES = 32 * 1024 * 1024
MAX_CANDIDATES = 1000
VECTOR_ATOL = 2e-6
VECTOR_RTOL = 2e-6
PAYLOAD_INDEXES: dict[str, str] = {
    **{
        field: "bool" if kind is bool else "integer" if kind is int else "keyword"
        for field, kind in FIELD_TYPES.items()
    },
    "release_id": "keyword",
    "embedding_space_id": "keyword",
    "canonical_document_id": "keyword",
}


class QdrantError(ValueError):
    """An unavailable service or index invariant failed; response bodies are omitted."""


class QdrantHTTPError(QdrantError):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"Qdrant returned HTTP {status_code}; response body omitted")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        # Do not forward the API key to a redirect target.
        return None


class Transport(Protocol):
    def request(
        self, method: str, path: str, body: Mapping[str, object] | None = None
    ) -> dict[str, Any]: ...


class QdrantREST:
    """Bounded JSON I/O, finite timeouts, no redirects or automatic write retries."""

    def __init__(self, url: str, *, api_key: str | None = None, timeout: float = 30.0) -> None:
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Qdrant URL must be HTTP(S) without credentials, query, or fragment")
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not (0 < timeout <= 300 and math.isfinite(timeout))
        ):
            raise ValueError("Qdrant timeout must be finite and in (0,300]")
        if api_key is not None and (not api_key or any(c in api_key for c in "\r\n")):
            raise ValueError("Qdrant API key must be nonempty without header control characters")
        self._url = url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._opener = build_opener(_NoRedirect())

    def request(
        self, method: str, path: str, body: Mapping[str, object] | None = None
    ) -> dict[str, Any]:
        if not path.startswith("/") or ".." in path or path.startswith("//"):
            raise ValueError("Qdrant request path must be a local absolute API path")
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self._api_key is not None:
            headers["api-key"] = self._api_key
        encoded = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
        request = Request(self._url + path, data=encoded, headers=headers, method=method)
        maximum_response_bytes = runtime_limits().http_response_bytes
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                raw = response.read(maximum_response_bytes + 1)
        except HTTPError as error:
            raise QdrantHTTPError(error.code) from None
        except (URLError, OSError, TimeoutError) as error:
            raise QdrantError(
                f"Qdrant request failed ({type(error).__name__}); URL omitted"
            ) from None
        if len(raw) > maximum_response_bytes:
            raise QdrantError("Qdrant JSON response exceeded the explicit byte limit")
        try:
            result = json.loads(raw, parse_constant=_reject_constant)
        except (ValueError, UnicodeError, RecursionError) as error:
            raise QdrantError("Qdrant returned invalid finite JSON") from error
        if not isinstance(result, dict):
            raise QdrantError("Qdrant returned a non-object response")
        return cast(dict[str, Any], result)


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON number: {value}")


def _result(response: dict[str, Any]) -> Any:
    if response.get("status") != "ok" or "result" not in response:
        raise QdrantError("Qdrant response did not report successful operation")
    return response["result"]


def _integer(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise QdrantError(f"Qdrant returned invalid {name}")
    return value


class QdrantIndex:
    def __init__(
        self,
        url: str,
        *,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: Transport | None = None,
    ) -> None:
        self.transport = transport or QdrantREST(url, api_key=api_key, timeout=timeout)

    def server_version(self) -> str:
        value = self.transport.request("GET", "/").get("version")
        if not isinstance(value, str) or not value.strip():
            raise QdrantError("Qdrant did not report its server version")
        return value

    def collection_info(self, name: str) -> dict[str, Any]:
        value = _result(self.transport.request("GET", f"/collections/{name}"))
        if not isinstance(value, dict):
            raise QdrantError("Qdrant returned invalid collection information")
        return cast(dict[str, Any], value)

    @staticmethod
    def _configuration(corpus: CommittedCorpus, spec: IndexSpecification) -> dict[str, object]:
        return {
            "vectors": {
                "size": corpus.release.embedding.dimension,
                "distance": "Cosine",
                "datatype": "float32",
                "on_disk": spec.vectors_on_disk,
            },
            "shard_number": 1,
            "replication_factor": 1,
            "write_consistency_factor": 1,
            "on_disk_payload": True,
            "hnsw_config": {
                "m": spec.hnsw_m,
                "ef_construct": spec.hnsw_ef_construct,
                "full_scan_threshold": spec.full_scan_threshold_kb,
                "on_disk": spec.hnsw_on_disk,
            },
            "optimizers_config": {
                "default_segment_number": 1,
                "indexing_threshold": spec.indexing_threshold_kb,
            },
        }

    def _check_configuration(
        self, info: dict[str, Any], corpus: CommittedCorpus, spec: IndexSpecification
    ) -> None:
        try:
            config = info["config"]
            params = config["params"]
            vectors = params["vectors"]
            if (
                vectors["size"] != corpus.release.embedding.dimension
                or vectors["distance"] != "Cosine"
                or vectors.get("datatype", "float32") != "float32"
                or vectors.get("on_disk", False) != spec.vectors_on_disk
                or vectors.get("quantization_config") is not None
                or vectors.get("hnsw_config") is not None
                or vectors.get("multivector_config") is not None
                or config.get("quantization_config") is not None
                or params["shard_number"] != 1
                or params["replication_factor"] != 1
            ):
                raise QdrantError("collection vector configuration differs from the pinned release")
            hnsw = config["hnsw_config"]
            if (
                hnsw["m"] != spec.hnsw_m
                or hnsw["ef_construct"] != spec.hnsw_ef_construct
                or hnsw["full_scan_threshold"] != spec.full_scan_threshold_kb
                or hnsw.get("on_disk", False) != spec.hnsw_on_disk
            ):
                raise QdrantError("collection HNSW configuration differs from the recorded policy")
            optimizer = config["optimizer_config"]
            if (
                optimizer["indexing_threshold"] != spec.indexing_threshold_kb
                or optimizer["default_segment_number"] != 1
            ):
                raise QdrantError(
                    "collection optimizer configuration differs from the recorded policy"
                )
        except (KeyError, TypeError, AttributeError) as error:
            raise QdrantError("collection configuration is incomplete") from error

    def _indexes_ready(
        self, info: dict[str, Any], corpus: CommittedCorpus, spec: IndexSpecification
    ) -> bool:
        if info.get("status") != "green" or info.get("optimizer_status") != "ok":
            return False
        fields = info.get("payload_schema")
        if not isinstance(fields, dict) or any(
            not isinstance(fields.get(name), dict) or fields[name].get("data_type") != kind
            for name, kind in PAYLOAD_INDEXES.items()
        ):
            return False
        indexed = _integer(info.get("indexed_vectors_count"), "indexed vector count")
        # A mutable segment below the explicitly recorded threshold can remain
        # unindexed. Enforce a conservative one-segment allowance; green alone
        # does not establish that HNSW construction completed.
        allowance = (spec.indexing_threshold_kb * 1024) // (4 * corpus.release.embedding.dimension)
        return indexed >= max(0, len(corpus.points) - allowance)

    def count(self, name: str) -> int:
        value = _result(
            self.transport.request("POST", f"/collections/{name}/points/count", {"exact": True})
        )
        if not isinstance(value, dict):
            raise QdrantError("Qdrant returned invalid exact count")
        return _integer(value.get("count"), "exact point count")

    def _check_point(self, value: object, corpus: CommittedCorpus) -> CorpusPoint:
        if not isinstance(value, dict) or not isinstance(value.get("payload"), dict):
            raise QdrantError("indexed point is missing its checked payload")
        passage_id = value["payload"].get("passage_id")
        if not isinstance(passage_id, str) or passage_id not in corpus.by_passage_id:
            raise QdrantError("indexed point does not belong to the committed corpus")
        point = corpus.by_passage_id[passage_id]
        if value.get("id") != point.point_id or canonical_json(value["payload"]) != canonical_json(
            point.payload(corpus.release)
        ):
            raise QdrantError("indexed point ID/payload differs from its committed source mapping")
        vector = value.get("vector")
        if not isinstance(vector, list) or len(vector) != corpus.release.embedding.dimension:
            raise QdrantError("indexed vector dimension differs from the declared embedding space")
        if any(type(item) not in {int, float} for item in vector):
            raise QdrantError("indexed vector contains non-numeric coordinates")
        actual = np.asarray(vector, dtype=np.float64)
        expected = point.vector.astype(np.float64)
        expected /= np.linalg.norm(expected)
        if not np.isfinite(actual).all() or not np.allclose(
            actual, expected, atol=VECTOR_ATOL, rtol=VECTOR_RTOL
        ):
            raise QdrantError("indexed vector does not align with the original float32 source row")
        return point

    def _verify_points(
        self, corpus: CommittedCorpus, spec: IndexSpecification, *, complete: bool
    ) -> None:
        name = collection_name(corpus.release.release_id, spec)
        expected_count = len(corpus.points)
        count = self.count(name)
        if count > expected_count or (complete and count != expected_count):
            raise QdrantError("Qdrant exact point count differs from unique source passages")
        seen: set[str] = set()
        offset: object = None
        offsets: set[str] = set()
        while True:
            request: dict[str, object] = {
                "limit": spec.import_batch_rows,
                "with_payload": True,
                "with_vector": True,
            }
            if offset is not None:
                request["offset"] = offset
            result = _result(
                self.transport.request("POST", f"/collections/{name}/points/scroll", request)
            )
            if not isinstance(result, dict) or not isinstance(result.get("points"), list):
                raise QdrantError("Qdrant returned invalid point scroll")
            if len(result["points"]) > spec.import_batch_rows:
                raise QdrantError("Qdrant scroll exceeded the requested page bound")
            for value in result["points"]:
                point = self._check_point(value, corpus)
                if point.passage.passage_id in seen:
                    raise QdrantError("Qdrant scroll repeated a point")
                seen.add(point.passage.passage_id)
                if len(seen) > expected_count:
                    raise QdrantError("Qdrant scroll exceeds the committed source count")
            offset = result.get("next_page_offset")
            if offset is None:
                break
            if not result["points"] or not isinstance(offset, (str, int)) or str(offset) in offsets:
                raise QdrantError("Qdrant scroll cursor failed to advance")
            offsets.add(str(offset))
        if len(seen) != count or (complete and seen != set(corpus.by_passage_id)):
            raise QdrantError("Qdrant point inventory has omissions or duplicate mappings")

    def import_release(
        self,
        corpus: CommittedCorpus,
        spec: IndexSpecification | None = None,
        *,
        indexing_timeout: float = 120.0,
    ) -> QdrantValidation:
        policy = IndexSpecification.model_validate(spec or IndexSpecification())
        name = collection_name(corpus.release.release_id, policy)
        try:
            info = self.collection_info(name)
        except QdrantHTTPError as error:
            if error.status_code != 404:
                raise
            try:
                _result(
                    self.transport.request(
                        "PUT", f"/collections/{name}", self._configuration(corpus, policy)
                    )
                )
            except QdrantHTTPError as create_error:
                if create_error.status_code not in {400, 409}:
                    raise
                # Concurrent identical imports may race collection creation;
                # their configuration must still match exactly below.
            info = self.collection_info(name)
        self._check_configuration(info, corpus, policy)
        self._verify_points(corpus, policy, complete=False)
        if self.count(name) == len(corpus.points) and self._indexes_ready(info, corpus, policy):
            return self.validate(corpus, policy)
        for field, kind in PAYLOAD_INDEXES.items():
            schema = info.get("payload_schema", {}).get(field)
            if schema is not None and schema.get("data_type") != kind:
                raise QdrantError("existing payload index has an incompatible type")
            if schema is None:
                _result(
                    self.transport.request(
                        "PUT",
                        f"/collections/{name}/index?wait=true",
                        {"field_name": field, "field_schema": kind},
                    )
                )
        for start in range(0, len(corpus.points), policy.import_batch_rows):
            points = [
                {
                    "id": point.point_id,
                    "vector": point.vector.tolist(),
                    "payload": point.payload(corpus.release),
                }
                for point in corpus.points[start : start + policy.import_batch_rows]
            ]
            result = _result(
                self.transport.request(
                    "PUT", f"/collections/{name}/points?wait=true", {"points": points}
                )
            )
            if not isinstance(result, dict) or result.get("status") != "completed":
                raise QdrantError("point upsert was not durably completed")
        self.wait_ready(corpus, policy, timeout=indexing_timeout)
        return self.validate(corpus, policy)

    def ready(self, corpus: CommittedCorpus, spec: IndexSpecification | None = None) -> bool:
        policy = IndexSpecification.model_validate(spec or IndexSpecification())
        name = collection_name(corpus.release.release_id, policy)
        try:
            info = self.collection_info(name)
            self._check_configuration(info, corpus, policy)
            return self._indexes_ready(info, corpus, policy) and self.count(name) == len(
                corpus.points
            )
        except QdrantError:
            return False

    def wait_ready(
        self,
        corpus: CommittedCorpus,
        spec: IndexSpecification | None = None,
        *,
        timeout: float = 120.0,
    ) -> None:
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not (0 < timeout <= 600 and math.isfinite(timeout))
        ):
            raise ValueError("indexing timeout must be finite and in (0,600]")
        deadline = time.monotonic() + timeout
        while not self.ready(corpus, spec):
            if time.monotonic() >= deadline:
                raise QdrantError(
                    "Qdrant required indexing did not finish before the explicit deadline"
                )
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

    def validate(
        self, corpus: CommittedCorpus, spec: IndexSpecification | None = None
    ) -> QdrantValidation:
        policy = IndexSpecification.model_validate(spec or IndexSpecification())
        name = collection_name(corpus.release.release_id, policy)
        info = self.collection_info(name)
        self._check_configuration(info, corpus, policy)
        if not self._indexes_ready(info, corpus, policy):
            raise QdrantError("required collection and payload indexes are not ready")
        self._verify_points(corpus, policy, complete=True)
        return QdrantValidation.create(
            release_id=corpus.release.release_id,
            embedding_space_id=corpus.release.embedding.embedding_space_id,
            collection_name=name,
            index_spec=policy,
            dimension=corpus.release.embedding.dimension,
            source_rows=corpus.source_rows,
            point_count=len(corpus.points),
            inventory_sha256=corpus.inventory_sha256,
            server_version=self.server_version(),
            payload_fields=tuple(sorted(PAYLOAD_INDEXES)),
        )

    def query(
        self,
        corpus: CommittedCorpus,
        vector: npt.NDArray[np.float32],
        filters: FilterSpec,
        limit: int,
        *,
        spec: IndexSpecification | None = None,
        hnsw_ef: int = 128,
    ) -> tuple[AnnHit, ...]:
        if type(limit) is not int or not 1 <= limit <= MAX_CANDIDATES:
            raise ValueError(f"candidate limit must be between 1 and {MAX_CANDIDATES}")
        if type(hnsw_ef) is not int or not 1 <= hnsw_ef <= 4096:
            raise ValueError("hnsw_ef must be between 1 and 4096")
        if not isinstance(vector, np.ndarray) or vector.ndim != 1:
            raise ValueError("query vector must be one-dimensional float32")
        checked = validate_encoder_output(
            vector[None, :], specification=corpus.release.embedding, expected_rows=1
        )
        filters = FilterSpec.model_validate(filters)
        name = collection_name(corpus.release.release_id, spec)
        request: dict[str, object] = {
            "query": checked[0].tolist(),
            "limit": limit,
            "params": {"exact": False, "hnsw_ef": hnsw_ef},
            "with_payload": True,
            "with_vector": True,
        }
        if filters.all:
            request["filter"] = to_qdrant_filter(filters)
        result = _result(
            self.transport.request("POST", f"/collections/{name}/points/query", request)
        )
        if not isinstance(result, dict) or not isinstance(result.get("points"), list):
            raise QdrantError("Qdrant returned invalid query results")
        if len(result["points"]) > limit:
            raise QdrantError("Qdrant query exceeded the declared candidate limit")
        hits: list[AnnHit] = []
        seen: set[str] = set()
        for value in result["points"]:
            point = self._check_point(value, corpus)
            passage_id = point.passage.passage_id
            if passage_id in seen or not matches_filter(filters, point.passage.filter_metadata()):
                raise QdrantError("Qdrant query repeated a passage or violated its filter")
            score = value.get("score")
            if (
                type(score) not in {int, float}
                or not math.isfinite(score)
                or not -1.00001 <= score <= 1.00001
            ):
                raise QdrantError("Qdrant returned an invalid finite cosine score")
            hits.append(AnnHit(passage_id=passage_id, score=max(-1.0, min(1.0, float(score)))))
            seen.add(passage_id)
        return tuple(sorted(hits, key=lambda item: (-item.score, item.passage_id)))
