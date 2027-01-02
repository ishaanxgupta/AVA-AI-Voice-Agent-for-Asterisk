"""Operator settings for caller memory. Keys stay in the environment, never in YAML."""
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator


def _not_built_in(name: str) -> str:
    if name in ("static", "dynamic"):
        raise ValueError("static and dynamic are built-in profile sections, not buckets")
    return name


BucketName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$"), AfterValidator(_not_built_in)]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class CallerMemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    enabled: bool = False
    summary_provider: Annotated[str, StringConstraints(strip_whitespace=True, max_length=128)] = ""
    about: Description = "Recaps of phone calls between one caller and a business's voice agent."
    buckets: dict[BucketName, Description] = Field(
        default_factory=lambda: {
            "about_the_caller": "Lasting facts about the caller and what they own, use or have bought.",
            "caller_preferences": "How the caller likes things done: times, contact, access, people.",
            "open_issues": "Problems, bookings or promises that are not finished yet.",
        },
        min_length=1, max_length=10,
    )
    search_message: Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)] = (
        "Okay, let me gather more details on this."
    )

    @model_validator(mode="after")
    def recap_needs_a_model(self):
        if self.enabled and not self.summary_provider:
            raise ValueError("Set caller_memory.summary_provider to the LLM that writes the call recap")
        return self
