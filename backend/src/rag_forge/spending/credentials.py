"""Explicit, backend-only loading; ordinary API startup never loads these settings."""

import os
from re import fullmatch
from uuid import UUID, uuid4

from pydantic import PrivateAttr, SecretStr

from rag_forge.spending.models import Code, Contract, Denied


class PaidConfiguration(Contract):
    enabled: bool = False
    _credential: SecretStr | None = PrivateAttr(default=None)
    _identity: UUID = PrivateAttr(default_factory=uuid4)

    def __init__(
        self, *, enabled: bool = False, credential: SecretStr | None = None
    ) -> None:
        if type(enabled) is not bool or (
            credential is not None
            and (
                not isinstance(credential, SecretStr)
                or not fullmatch(r"[!-~]{16,512}", credential.get_secret_value())
            )
        ):
            raise ValueError("Invalid paid configuration")
        if enabled and credential is None:
            raise ValueError("Enabled paid mode requires a local credential")
        super().__init__(enabled=enabled)
        self._credential = credential

    @classmethod
    def from_environment(cls) -> "PaidConfiguration":
        mode = os.getenv("RAG_FORGE_PAID_MODE", "false")
        if mode not in ("true", "false"):
            raise ValueError("Invalid paid mode")
        value = os.getenv("RAG_FORGE_PAID_CREDENTIAL")
        return cls(
            enabled=(mode == "true"),
            credential=None if value is None else SecretStr(value),
        )

    def for_transport(self) -> SecretStr:
        if not self.enabled or self._credential is None:
            raise Denied(Code.DISABLED)
        return self._credential

    @property
    def identity(self) -> UUID:
        """Random configuration identity, never derived from the credential."""
        return self._identity
