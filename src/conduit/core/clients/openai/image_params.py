from __future__ import annotations
from pydantic import BaseModel, Field
from enum import Enum


class OpenAIImageModel(str, Enum):
    """Available OpenAI image generation models (gpt-image family)"""

    GPT_IMAGE_2_5_FLARE = "gpt-image-2.5-flare"  # speed-optimized
    GPT_IMAGE_2_5_SUNBURST = "gpt-image-2.5-sunburst"  # quality-optimized


class OpenAIImageSize(str, Enum):
    """Available image sizes (all gpt-image-2.5 models)"""

    SIZE_1024 = "1024x1024"
    SIZE_1536_1024 = "1536x1024"
    SIZE_1024_1536 = "1024x1536"
    AUTO = "auto"


class OpenAIImageQuality(str, Enum):
    """Image quality (gpt-image family; DALL-E's standard/hd are rejected)"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    AUTO = "auto"


class OpenAIImageParams(BaseModel):
    """Parameters for OpenAI image generation (gpt-image family).

    The gpt-image API always returns b64_json and rejects DALL-E's
    `style` and `response_format` parameters.
    """

    model: OpenAIImageModel = Field(
        default=OpenAIImageModel.GPT_IMAGE_2_5_FLARE,
        description="Image model to use (flare=speed, sunburst=quality)",
    )
    size: OpenAIImageSize = Field(
        default=OpenAIImageSize.SIZE_1024,
        description="Size of generated image",
    )
    quality: OpenAIImageQuality = Field(
        default=OpenAIImageQuality.AUTO,
        description="Image quality",
    )
    n: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Number of images to generate",
    )
