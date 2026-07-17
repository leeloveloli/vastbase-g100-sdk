class VastbaseError(Exception):
    """Base exception for Vastbase G100 SDK errors."""


class VastbaseFeatureError(VastbaseError):
    """Raised when a Milvus-style API cannot be mapped to Vastbase safely."""


class VastbaseValidationError(VastbaseError, ValueError):
    """Raised when SDK input validation fails."""

