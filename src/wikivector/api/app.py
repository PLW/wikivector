"""Thin FastAPI routes over the application layer, with bounded blocking work.

JSON is validated through each strict record's JSON boundary, allowing JSON
arrays to become tuple fields without relaxing scalar coercion. Liveness does
not call the application, databases, model, or execution pool. Startup checks
compatibility but never migrates or activates a release.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from threading import BoundedSemaphore
from typing import Annotated, Any, Literal, Protocol

from fastapi import FastAPI, Path, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ValidationError
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from wikivector.api.executor import BoundedExecutor, ExecutorBusy, ExecutorClosed
from wikivector.api.records import ExportDownload, SearchRequest, SelectionCreateRequest
from wikivector.catalog.errors import (
    CatalogConflict,
    CatalogNotFound,
    CatalogUnavailable,
    LeaseLost,
    SchemaMismatch,
)
from wikivector.contracts import Record
from wikivector.index.qdrant import QdrantError
from wikivector.service.errors import SelectionIncomplete, ServiceNotReady
from wikivector.storage.base import IntegrityError

type JsonResult = Record | dict[str, object]
type ExportFormat = Literal["jsonl", "parquet"]
JobPath = Annotated[str, Path(pattern=r"^selection-job:v1:[0-9a-f]{64}$")]
ReleaseQuery = Annotated[str | None, Query(pattern=r"^catalog-release:v1:[0-9a-f]{64}$")]


class ServiceApplication(Protocol):
    def startup(self) -> None: ...

    def close(self) -> None: ...

    def readiness(self) -> dict[str, object]: ...

    def search(self, request: SearchRequest) -> JsonResult: ...

    def submit_selection(self, request: SelectionCreateRequest) -> JsonResult: ...

    def selection_status(self, job_id: str) -> JsonResult: ...

    def selection_results(self, job_id: str, *, cursor: str | None, limit: int) -> JsonResult: ...

    def selection_export(
        self, job_id: str, *, format: ExportFormat, part: int | None
    ) -> ExportDownload | dict[str, object]: ...

    def cancel_selection(self, job_id: str) -> JsonResult: ...

    def resume_selection(self, job_id: str) -> JsonResult: ...

    def passage(self, passage_id: str, *, release_id: str | None) -> JsonResult: ...

    def document(self, document_id: str, *, release_id: str | None) -> JsonResult: ...

    def release(self, release_id: str) -> JsonResult: ...


def _error(status: int, code: str, message: str, *, retry: bool = False) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message}},
        headers={"Retry-After": "1"} if retry else None,
    )


class RequestBoundsMiddleware:
    """Bound admitted requests and actual body bytes before JSON decoding."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        maximum_body_bytes: int,
        maximum_requests: int,
    ) -> None:
        self.app = app
        self.maximum_body_bytes = maximum_body_bytes
        self._requests = BoundedSemaphore(maximum_requests)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") == "/health/live":
            await self.app(scope, receive, send)
            return
        if not self._requests.acquire(blocking=False):
            await _error(503, "busy", "HTTP request capacity is full; retry shortly", retry=True)(
                scope, receive, send
            )
            return
        try:
            await self._bounded_request(scope, receive, send)
        finally:
            self._requests.release()

    async def _bounded_request(self, scope: Scope, receive: Receive, send: Send) -> None:
        for key, value in scope.get("headers", []):
            if key.lower() == b"content-length":
                try:
                    length = int(value)
                except ValueError:
                    length = -1
                if length < 0:
                    await _error(400, "invalid_length", "Invalid Content-Length header")(
                        scope, receive, send
                    )
                    return
                if length > self.maximum_body_bytes:
                    await self._too_large(scope, receive, send)
                    return
        if scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return
        # Requests are small JSON objects, so a bounded read before dispatch is
        # simpler than raising from a downstream receive after response start.
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.maximum_body_bytes:
                await self._too_large(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)

    async def _too_large(self, scope: Scope, receive: Receive, send: Send) -> None:
        await _error(
            413, "request_too_large", f"Request body exceeds {self.maximum_body_bytes} bytes"
        )(scope, receive, send)


async def _parse[Model: BaseModel](request: Request, model: type[Model]) -> Model:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        from fastapi import HTTPException

        raise HTTPException(status_code=415, detail="Content-Type must be application/json")
    raw = await request.body()

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        value: dict[str, object] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate JSON object keys are forbidden")
            value[key] = item
        return value

    def finite_constant(value: str) -> None:
        raise ValueError("JSON numeric constants must be finite")

    try:
        json.loads(
            raw.decode("utf-8"), object_pairs_hook=unique_object, parse_constant=finite_constant
        )
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("request body must contain valid UTF-8 JSON") from error
    return model.model_validate_json(raw)


def _response(value: JsonResult, *, status_code: int = 200) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=jsonable_encoder(value))


class WikiVectorAPI(FastAPI):
    def openapi(self) -> dict[str, Any]:
        specification = super().openapi()
        schemas = specification.setdefault("components", {}).setdefault("schemas", {})
        request_models: dict[str, type[BaseModel]] = {
            "SearchRequest": SearchRequest,
            "SelectionCreateRequest": SelectionCreateRequest,
        }
        for name, model in request_models.items():
            schema = model.model_json_schema(ref_template="#/components/schemas/{model}")
            schemas.update(schema.pop("$defs", {}))
            schemas[name] = schema
        return specification


def create_app(
    application: ServiceApplication,
    *,
    maximum_request_bytes: int = 65_536,
    workers: int = 4,
    pending_requests: int = 8,
) -> FastAPI:
    if type(maximum_request_bytes) is not int or not 1024 <= maximum_request_bytes <= 1024**2:
        raise ValueError("maximum_request_bytes must be an integer between 1024 and 1048576")
    pool = BoundedExecutor(workers=workers, pending=pending_requests, name="wikivector-http")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            await pool.run(application.startup)
            yield
        finally:
            # Drain request work before closing the model it may still use.
            await asyncio.to_thread(pool.close)
            await asyncio.to_thread(application.close)

    app = WikiVectorAPI(
        title="WikiVector",
        version="v1",
        description="Bounded ANN search and durable exhaustive selections over committed releases.",
        lifespan=lifespan,
    )
    app.add_middleware(
        RequestBoundsMiddleware,
        maximum_body_bytes=maximum_request_bytes,
        maximum_requests=workers + pending_requests,
    )

    async def domain_error(request: Request, error: Exception) -> JSONResponse:
        if isinstance(error, (ExecutorBusy, ExecutorClosed)):
            return _error(503, "busy", "Execution capacity unavailable; retry shortly", retry=True)
        if isinstance(error, CatalogNotFound):
            return _error(404, "not_found", str(error))
        if isinstance(error, (CatalogConflict, LeaseLost, SelectionIncomplete)):
            return _error(409, "conflict", str(error))
        if isinstance(
            error,
            (CatalogUnavailable, SchemaMismatch, IntegrityError, ServiceNotReady, QdrantError),
        ):
            return _error(
                503, "unavailable", "A required service or committed artifact is unavailable"
            )
        if isinstance(error, (ValidationError, RequestValidationError)):
            # Include the useful path and reason, never an unbounded input echo.
            issues = [
                {"location": list(item["loc"]), "message": item["msg"], "type": item["type"]}
                for item in error.errors()
            ]
            return JSONResponse(
                status_code=422, content={"error": {"code": "invalid_request", "issues": issues}}
            )
        if isinstance(error, ValueError):
            return _error(422, "invalid_request", str(error))
        return _error(500, "internal_error", "The request could not be completed")

    for error_type in (
        ExecutorBusy,
        ExecutorClosed,
        CatalogNotFound,
        CatalogConflict,
        CatalogUnavailable,
        LeaseLost,
        SchemaMismatch,
        IntegrityError,
        ServiceNotReady,
        SelectionIncomplete,
        QdrantError,
        ValidationError,
        RequestValidationError,
        ValueError,
        Exception,
    ):
        app.add_exception_handler(error_type, domain_error)

    @app.get("/health/live", tags=["health"])
    async def liveness() -> dict[str, object]:
        return {"alive": True, "service": "wikivector", "api_version": "v1"}

    @app.get("/health/ready", tags=["health"])
    async def readiness() -> JSONResponse:
        result = await pool.run(application.readiness)
        return JSONResponse(
            status_code=200 if result.get("ready") is True else 503,
            content=jsonable_encoder(result),
        )

    def request_schema(name: str) -> dict[str, object]:
        return {
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {"schema": {"$ref": f"#/components/schemas/{name}"}}
                },
            }
        }

    @app.post("/v1/search", tags=["search"], openapi_extra=request_schema("SearchRequest"))
    async def search(request: Request) -> JSONResponse:
        value = await _parse(request, SearchRequest)
        return _response(await pool.run(application.search, value))

    @app.post(
        "/v1/selections",
        tags=["selections"],
        openapi_extra=request_schema("SelectionCreateRequest"),
    )
    async def submit_selection(request: Request) -> JSONResponse:
        value = await _parse(request, SelectionCreateRequest)
        return _response(await pool.run(application.submit_selection, value), status_code=202)

    @app.get("/v1/selections/{job_id}", tags=["selections"])
    async def selection_status(job_id: JobPath) -> JSONResponse:
        return _response(await pool.run(application.selection_status, job_id))

    @app.get("/v1/selections/{job_id}/results", tags=["selections"])
    async def selection_results(
        job_id: JobPath,
        cursor: Annotated[str | None, Query(min_length=1, max_length=8192)] = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ) -> JSONResponse:
        return _response(
            await pool.run(application.selection_results, job_id, cursor=cursor, limit=limit)
        )

    @app.get("/v1/selections/{job_id}/export", tags=["selections"])
    async def selection_export(
        job_id: JobPath,
        format: ExportFormat = "jsonl",
        part: Annotated[int | None, Query(ge=0, le=1_000_000)] = None,
    ) -> Response:
        result = await pool.run(application.selection_export, job_id, format=format, part=part)
        if isinstance(result, ExportDownload):
            return Response(
                content=result.data,
                media_type=result.media_type,
                headers={"Content-Disposition": f'attachment; filename="{result.filename}"'},
            )
        return _response(result)

    @app.post("/v1/selections/{job_id}/cancel", tags=["selections"])
    async def cancel_selection(job_id: JobPath) -> JSONResponse:
        return _response(await pool.run(application.cancel_selection, job_id))

    @app.post("/v1/selections/{job_id}/resume", tags=["selections"])
    async def resume_selection(job_id: JobPath) -> JSONResponse:
        return _response(await pool.run(application.resume_selection, job_id))

    @app.get("/v1/passages/{passage_id}", tags=["provenance"])
    async def passage(
        passage_id: Annotated[str, Path(pattern=r"^passage:v1:[0-9a-f]{64}$")],
        release_id: ReleaseQuery = None,
    ) -> JSONResponse:
        return _response(await pool.run(application.passage, passage_id, release_id=release_id))

    @app.get("/v1/documents/{document_id}", tags=["provenance"])
    async def document(
        document_id: Annotated[str, Path(pattern=r"^(?:canonical-)?document:v1:[0-9a-f]{64}$")],
        release_id: ReleaseQuery = None,
    ) -> JSONResponse:
        return _response(await pool.run(application.document, document_id, release_id=release_id))

    @app.get("/v1/releases/{release_id}", tags=["provenance"])
    async def release(
        release_id: Annotated[str, Path(pattern=r"^catalog-release:v1:[0-9a-f]{64}$")],
    ) -> JSONResponse:
        return _response(await pool.run(application.release, release_id))

    return app
