"""Process-local browser request binding for sensitive local API routes."""

import secrets

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

LOCAL_HOSTS = ("127.0.0.1", "localhost")
LOCAL_ORIGINS = frozenset(f"http://{host}:8000" for host in LOCAL_HOSTS)
TOKEN_HEADER = "x-rag-forge-request-token"
BOOTSTRAP_HEADER = "x-rag-forge-local"


class RequestBinding:
    def __init__(self) -> None:
        self._token = secrets.token_urlsafe(32)

    @staticmethod
    def _require_local_origin(request: Request) -> None:
        hosts = request.headers.getlist("host")
        origins = request.headers.getlist("origin")
        if (
            len(hosts) != 1
            or len(origins) != 1
            or origins[0] not in LOCAL_ORIGINS
            or origins[0] != f"http://{hosts[0]}"
        ):
            raise HTTPException(status_code=403, detail="Local request required")

    async def issue(self, request: Request) -> JSONResponse:
        self._require_local_origin(request)
        if request.headers.getlist(BOOTSTRAP_HEADER) != ["1"]:
            raise HTTPException(status_code=403, detail="Local request required")
        return JSONResponse(
            {"token": self._token}, headers={"Cache-Control": "no-store"}
        )

    async def require(self, request: Request) -> None:
        self._require_local_origin(request)
        tokens = request.headers.getlist(TOKEN_HEADER)
        if (
            len(tokens) != 1
            or len(tokens[0]) != len(self._token)
            or not tokens[0].isascii()
            or not secrets.compare_digest(tokens[0], self._token)
        ):
            raise HTTPException(status_code=403, detail="Local request required")
