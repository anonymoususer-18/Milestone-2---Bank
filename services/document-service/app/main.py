"""document-service: upload, list, fetch and delete bank policy documents in Azure Blob Storage (ADMIN only).

Data store: the Azure Blob container `bank-policies` (AZURE_STORAGE_CONTAINER). This service is the
only owner of that container. ai-assistant-service reads blobs through the internal endpoints below.
"""
from __future__ import annotations

import base64
import logging
import os
import re
from datetime import datetime, timezone
from functools import lru_cache

from azure.core.exceptions import AzureError, ResourceExistsError, ResourceNotFoundError
from azure.storage.blob import BlobServiceClient, ContainerClient, ContentSettings
from fastapi import Depends, File, UploadFile
from fastapi.responses import Response

from bank_common import create_app
from bank_common.errors import ApiError
from bank_common.security import CurrentUser, require_admin, require_internal

log = logging.getLogger("document-service")
CONTAINER = os.getenv("AZURE_STORAGE_CONTAINER", "bank-policies")
MAX_BYTES = int(os.getenv("MAX_DOCUMENT_BYTES", str(10 * 1024 * 1024)))
ALLOWED = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain; charset=utf-8",
}
MAGIC = {".pdf": b"%PDF", ".docx": b"PK\x03\x04"}
NAME_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")


@lru_cache(maxsize=1)
def container() -> ContainerClient:
    conn = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")
    if not conn or "<" in conn:
        raise ApiError(503, "Azure Blob Storage is not configured (AZURE_STORAGE_CONNECTION_STRING)",
                       "BLOB_NOT_CONFIGURED")
    client = BlobServiceClient.from_connection_string(conn, connection_timeout=10, read_timeout=30)
    c = client.get_container_client(CONTAINER)
    try:
        c.create_container()
        log.info("created blob container %s", CONTAINER)
    except ResourceExistsError:
        pass
    return c


def blob_ping() -> bool:
    try:
        container().get_container_properties()
        return True
    except Exception:
        return False


app = create_app("document-service", checks={"azure_blob": blob_ping},
                 description="Bank policy documents in Azure Blob Storage")


def _describe(props) -> dict:
    md5 = props.content_settings.content_md5
    return {
        "name": props.name,
        "blob_path": f"{CONTAINER}/{props.name}",
        "size_bytes": props.size,
        "content_type": props.content_settings.content_type,
        "etag": props.etag.strip('"') if props.etag else None,
        "content_md5": base64.b64encode(md5).decode() if md5 else None,
        "last_modified": props.last_modified.isoformat() if props.last_modified else None,
        "uploaded_at": (props.metadata or {}).get("uploaded_at"),
        "uploaded_by": (props.metadata or {}).get("uploaded_by"),
    }


def _list() -> list[dict]:
    try:
        return [_describe(b) for b in container().list_blobs(include=["metadata"])]
    except AzureError as e:
        log.warning("blob list failed: %s", e)
        raise ApiError(503, "Azure Blob Storage unavailable", "BLOB_UNAVAILABLE")


def _validate_name(name: str) -> str:
    if not NAME_RX.match(name) or ".." in name:
        raise ApiError(422, "Invalid document name. Use letters, digits, '.', '_' or '-'", "INVALID_NAME")
    return name


@app.post("/documents", status_code=201, tags=["documents"])
async def upload(file: UploadFile = File(...), user: CurrentUser = Depends(require_admin)):
    name = _validate_name(os.path.basename(file.filename or ""))
    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED:
        raise ApiError(415, f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, TXT", "UNSUPPORTED_TYPE")
    data = await file.read()
    if not data:
        raise ApiError(422, "File is empty", "EMPTY_FILE")
    if len(data) > MAX_BYTES:
        raise ApiError(413, f"File exceeds {MAX_BYTES // (1024 * 1024)} MB limit", "FILE_TOO_LARGE")
    if ext in MAGIC and not data.startswith(MAGIC[ext]):
        raise ApiError(422, f"File content does not look like a valid {ext} file", "INVALID_CONTENT")

    blob = container().get_blob_client(name)
    existed = blob.exists()
    try:
        blob.upload_blob(data, overwrite=True,
                         content_settings=ContentSettings(content_type=ALLOWED[ext]),
                         metadata={"uploaded_by": user.username,
                                   "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    except AzureError as e:
        log.warning("blob upload failed: %s", e)
        raise ApiError(503, "Azure Blob Storage unavailable", "BLOB_UNAVAILABLE")
    props = blob.get_blob_properties()
    log.info("document uploaded", extra={"blob": name, "size": len(data), "replaced": existed})
    return {**_describe(props), "replaced": existed,
            "next_step": "POST /ai/ingest to (re)index this document for the AI assistant"}


@app.get("/documents", tags=["documents"])
def list_documents(_: CurrentUser = Depends(require_admin)):
    docs = _list()
    return {"container": CONTAINER, "count": len(docs), "documents": docs}


@app.get("/documents/{name}", tags=["documents"])
def download(name: str, _: CurrentUser = Depends(require_admin)):
    return _download(_validate_name(name))


@app.delete("/documents/{name}", tags=["documents"])
def delete(name: str, _: CurrentUser = Depends(require_admin)):
    try:
        container().delete_blob(_validate_name(name))
    except ResourceNotFoundError:
        raise ApiError(404, f"Document '{name}' not found", "DOCUMENT_NOT_FOUND")
    log.info("document deleted", extra={"blob": name})
    return {"deleted": name, "next_step": "POST /ai/ingest removes its chunks from the vector database"}


def _download(name: str) -> Response:
    try:
        stream = container().download_blob(name)
        data = stream.readall()
        ctype = stream.properties.content_settings.content_type or "application/octet-stream"
    except ResourceNotFoundError:
        raise ApiError(404, f"Document '{name}' not found", "DOCUMENT_NOT_FOUND")
    except AzureError:
        raise ApiError(503, "Azure Blob Storage unavailable", "BLOB_UNAVAILABLE")
    return Response(content=data, media_type=ctype, headers={"Content-Disposition": f'inline; filename="{name}"'})


# ---------------------------------------------------------------- internal (used by ai-assistant ingestion)
@app.get("/internal/documents", dependencies=[Depends(require_internal)], include_in_schema=False)
def internal_list():
    return {"container": CONTAINER, "documents": _list()}


@app.get("/internal/documents/{name}/content", dependencies=[Depends(require_internal)], include_in_schema=False)
def internal_content(name: str):
    return _download(_validate_name(name))
