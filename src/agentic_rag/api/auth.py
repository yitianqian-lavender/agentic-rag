"""Bearer token authentication for the API.

The expected token is bound at app creation (``create_app`` settings), not
read from global settings per request — the app instance and its token are
inseparable, which keeps injected test settings authoritative.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from hmac import compare_digest
from typing import Annotated

from fastapi import Header, HTTPException


def bearer_auth(token_roles: Mapping[str, str]) -> Callable[..., Awaitable[str]]:
    """Build a FastAPI dependency that requires ``Bearer <token>`` and returns its role.

    Every configured token is compared with ``hmac.compare_digest`` (constant
    time per comparison) and the loop never exits early, so response timing
    does not reveal which token, or how much of one, matched.

    Args:
        token_roles: Accepted tokens mapped to their access role (server config).

    Returns:
        Async dependency returning the caller's role, or raising 401 with a
        ``WWW-Authenticate: Bearer`` header on missing/malformed/wrong auth.
    """
    entries = [(token.encode(), role) for token, role in token_roles.items()]

    async def verify_token(
        authorization: Annotated[str | None, Header()] = None,
    ) -> str:
        def unauthorized(detail: str) -> HTTPException:
            return HTTPException(
                status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"}
            )

        if not authorization:
            raise unauthorized("Missing authorization header")

        parts = authorization.split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise unauthorized("Invalid authorization header format")

        presented = parts[1].encode()
        role: str | None = None
        for token, token_role in entries:
            if compare_digest(presented, token):
                role = token_role
        if role is None:
            raise unauthorized("Invalid token")
        return role

    return verify_token
