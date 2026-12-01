"""Server identity received over the RECAP wire protocol."""

from lerobot.common.metadata_recap import (
    atomic_write_json,
    validate_policy_identity as validate_checkpoint_identity,
)

IDENTITY_METADATA_KEY = "recap-policy-identity-bin"
__all__ = ["IDENTITY_METADATA_KEY", "atomic_write_json", "validate_policy_identity"]


def validate_policy_identity(identity):
    if validate_checkpoint_identity(identity)["identity_source"] != "server_checkpoint_files":
        raise ValueError("Missing server-verified RECAP model identity")
    return identity
