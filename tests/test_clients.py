from __future__ import annotations
from conduit.core.clients.openai.client import OpenAIClient
from conduit.core.clients.google.client import GoogleClient
from conduit.core.clients.ollama.client import OllamaClient
from conduit.core.clients.perplexity.client import PerplexityClient
from conduit.core.clients.openrouter.client import OpenRouterClient
from conduit.core.clients.alphablue.client import AlphablueClient
from conduit.core.clients.perplexity.payload import PerplexityPayload
from conduit.core.clients.perplexity.client import PRESET_MAP
from conduit.core.clients.perplexity.message_adapter import (
    convert_message_to_perplexity,
    message_text,
)
from conduit.domain.result.response_metadata import StopReason
from conduit.core.model.models.modelstore import ModelStore
from conduit.core.clients.anthropic.client import AnthropicClient
from conduit.utils.progress.verbosity import Verbosity
from conduit.domain.request.request import GenerationRequest
from conduit.domain.result.response import GenerationResponse
from conduit.domain.message.message import (
    UserMessage,
    SystemMessage,
    TextContent,
    AudioContent,
    ImageContent,
    AssistantMessage,
)
from conduit.domain.request.generation_params import GenerationParams
from conduit.domain.config.conduit_options import ConduitOptions
from conduit.core.parser.stream.protocol import AsyncStream
from pydantic import BaseModel
import json
import os
import httpx
import pytest
import base64
from pathlib import Path

AUDIO_PATH = (
    Path.home()
    / "Brian_Code"
    / "conduit-project"
    / "src"
    / "conduit"
    / "examples"
    / "harvard.mp3"
)
assert AUDIO_PATH.exists(), f"Audio file not found at {AUDIO_PATH}"
IMAGE_PATH = (
    Path.home()
    / "Brian_Code"
    / "conduit-project"
    / "src"
    / "conduit"
    / "examples"
    / "image.png"
)
assert IMAGE_PATH.exists(), f"Image file not found at {IMAGE_PATH}"


class Frog(BaseModel):
    """Test model for structured responses"""

    species: str
    age: int
    name: str
    occupation: str
    color: str
    legs: str
    continent: str


# OpenAI fixtures
@pytest.fixture
def openai_text_request():
    """Basic text generation request"""
    user_message = UserMessage(content="Hello, how are you?")
    messages = [user_message]
    model = "gpt-3.5-turbo-0125"
    params = GenerationParams(model=model)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def openai_stream_request():
    """Streaming text generation request"""
    user_message = UserMessage(content="Tell me a story about a brave knight.")
    messages = [user_message]
    model = "gpt-3.5-turbo-0125"
    params = GenerationParams(model=model, stream=True)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def openai_structured_request():
    """Structured response request"""
    user_message = UserMessage(
        content="Create a frog to delight me.",
    )
    messages = [user_message]
    model = "gpt-3.5-turbo-0125"
    params = GenerationParams(model=model, response_model=Frog)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


# Helper functions for multimodal tests
def load_audio_as_base64(audio_path: Path) -> str:
    """Load an audio file and convert to base64"""
    with open(audio_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def load_image_as_base64(image_path: Path) -> str:
    """Load an image file and convert to base64 data URL"""
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")
    # Determine image format from extension
    ext = image_path.suffix.lower()
    mime_type = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime_type};base64,{image_data}"


@pytest.fixture
def openai_audio_input_request():
    """Audio input request using harvard.mp3"""
    # Load the audio file
    audio_base64 = load_audio_as_base64(AUDIO_PATH)

    # Create multimodal content with text and audio
    text_content = TextContent(text="What does this audio say?")
    audio_content = AudioContent(data=audio_base64, format="mp3")

    user_message = UserMessage(content=[text_content, audio_content])
    messages = [user_message]

    # Use the audio-capable model
    model = "gpt-4o-audio-preview"
    params = GenerationParams(model=model, output_type="text")
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def openai_audio_generation_request():
    """Audio generation (TTS) request"""
    user_message = UserMessage(content="Hello, this is a test of text to speech.")
    messages = [user_message]

    # Default TTS model
    model = "tts-1"
    params = GenerationParams(model=model, output_type="audio")
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def openai_audio_transcription_request():
    """Audio transcription (Whisper) request using harvard.mp3"""
    # Load the audio file
    audio_base64 = load_audio_as_base64(AUDIO_PATH)

    # Create audio content
    audio_content = AudioContent(data=audio_base64, format="mp3")

    user_message = UserMessage(content=[audio_content])
    messages = [user_message]

    # Use the Whisper model
    model = "whisper-1"
    params = GenerationParams(model=model, output_type="transcription")
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def openai_image_analysis_request():
    """Image analysis (vision) request using image.png"""
    # Load the image file
    image_path = Path(__file__).parent / "image.png"
    image_url = load_image_as_base64(image_path)

    # Create multimodal content with text and image
    text_content = TextContent(text="What is in this image? Describe it in detail.")
    image_content = ImageContent(url=image_url, detail="high")

    user_message = UserMessage(content=[text_content, image_content])
    messages = [user_message]

    # Use the vision-capable model
    model = "gpt-4o"
    params = GenerationParams(model=model, output_type="text")
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def openai_image_generation_request():
    """Image generation (DALL-E) request"""
    user_message = UserMessage(
        content="A serene landscape with mountains and a lake at sunset"
    )
    messages = [user_message]

    # Default DALL-E model
    model = "dall-e-3"
    params = GenerationParams(model=model, output_type="image")
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


####################
# OpenAI Tests
####################


@pytest.mark.asyncio
async def test_openai_text_generation(openai_text_request):
    """Test text generation returns a GenerationResponse object"""
    client = OpenAIClient()
    result = await client.query(openai_text_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message content
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0

    # Verify request is preserved
    assert result.request == openai_text_request


@pytest.mark.asyncio
async def test_openai_streaming(openai_stream_request):
    """Test streaming returns an AsyncStream object"""
    client = OpenAIClient()
    result = await client.query(openai_stream_request)

    # For streaming, we should get an AsyncStream object directly
    assert isinstance(result, AsyncStream)


@pytest.mark.asyncio
async def test_openai_structured_response(openai_structured_request):
    """Test structured response returns a GenerationResponse with structured content"""
    client = OpenAIClient()
    result = await client.query(openai_structured_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify the parsed field contains the structured Frog object
    assert result.message.parsed is not None
    assert isinstance(result.message.parsed, Frog)
    assert hasattr(result.message.parsed, "species")
    assert hasattr(result.message.parsed, "age")
    assert hasattr(result.message.parsed, "name")
    assert hasattr(result.message.parsed, "occupation")
    assert hasattr(result.message.parsed, "color")
    assert hasattr(result.message.parsed, "legs")
    assert hasattr(result.message.parsed, "continent")

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0


####################
# OpenAI Audio Tests
####################


@pytest.mark.asyncio
async def test_openai_audio_input(openai_audio_input_request):
    """Test audio input (chat completions with audio)"""
    client = OpenAIClient()
    result = await client.query(openai_audio_input_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message content (should transcribe or understand the audio)
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0

    # Verify request is preserved
    assert result.request == openai_audio_input_request


@pytest.mark.asyncio
async def test_openai_audio_generation(openai_audio_generation_request):
    """Test audio generation (TTS)"""
    client = OpenAIClient()
    result = await client.query(openai_audio_generation_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message contains audio data (base64 encoded)
    assert result.message is not None
    assert result.message.content is not None
    assert isinstance(result.message.content, str)
    assert len(result.message.content) > 0

    # The content should be base64-encoded audio
    # Basic check: base64 strings are typically much longer than plain text
    assert len(result.message.content) > 1000

    # Verify request is preserved
    assert result.request == openai_audio_generation_request


@pytest.mark.asyncio
async def test_openai_audio_transcription(openai_audio_transcription_request):
    """Test audio transcription (Whisper)"""
    client = OpenAIClient()
    result = await client.query(openai_audio_transcription_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message contains transcribed text
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Harvard sentences should contain recognizable words
    assert any(
        word.lower() in result.content.lower() for word in ["the", "a", "and", "of"]
    )

    # Verify request is preserved
    assert result.request == openai_audio_transcription_request


####################
# OpenAI Image Tests
####################


@pytest.mark.asyncio
async def test_openai_image_analysis(openai_image_analysis_request):
    """Test image analysis (vision) using gpt-4o"""
    client = OpenAIClient()
    result = await client.query(openai_image_analysis_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message content (should describe the image)
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0

    # Verify request is preserved
    assert result.request == openai_image_analysis_request


@pytest.mark.asyncio
async def test_openai_image_generation(openai_image_generation_request):
    """Test image generation (DALL-E)"""
    client = OpenAIClient()
    result = await client.query(openai_image_generation_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message contains image data in the images field
    assert result.message is not None
    assert result.message.images is not None
    assert len(result.message.images) > 0

    # Check the first image
    first_image = result.message.images[0]
    assert first_image.b64_json is not None
    assert len(first_image.b64_json) > 1000  # Should be a long base64 string

    # Verify request is preserved
    assert result.request == openai_image_generation_request


####################
# Google Gemini Fixtures
####################


@pytest.fixture
def google_text_request():
    """Basic text generation request for Google Gemini"""
    user_message = UserMessage(content="Hello, how are you?")
    messages = [user_message]
    model = "flash"
    params = GenerationParams(model=model)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def google_stream_request():
    """Streaming text generation request for Google Gemini"""
    user_message = UserMessage(content="Tell me a story about a brave knight.")
    messages = [user_message]
    model = "flash"
    params = GenerationParams(model=model, stream=True)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def google_structured_request():
    """Structured response request for Google Gemini"""
    user_message = UserMessage(
        content="Create a frog to delight me.",
    )
    messages = [user_message]
    model = "flash"
    params = GenerationParams(model=model, response_model=Frog)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def google_image_analysis_request():
    """Image analysis (vision) request for Google Gemini"""
    # Load the image file
    image_url = load_image_as_base64(IMAGE_PATH)

    # Create multimodal content with text and image
    text_content = TextContent(text="What is in this image? Describe it in detail.")
    image_content = ImageContent(url=image_url, detail="high")

    user_message = UserMessage(content=[text_content, image_content])
    messages = [user_message]

    # Use the vision-capable model
    model = "flash"
    params = GenerationParams(model=model)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def google_audio_input_request():
    """Audio input request for Google Gemini (audio recognition)"""
    # Load the audio file
    audio_base64 = load_audio_as_base64(AUDIO_PATH)

    # Create multimodal content with text and audio
    text_content = TextContent(text="What does this audio say? Transcribe it.")
    audio_content = AudioContent(data=audio_base64, format="mp3")

    user_message = UserMessage(content=[text_content, audio_content])
    messages = [user_message]

    # Use the flash model (supports multimodal)
    model = "flash"
    params = GenerationParams(model=model)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


####################
# Google Gemini Tests
####################


@pytest.mark.asyncio
async def test_google_text_generation(google_text_request):
    """Test Google Gemini text generation returns a GenerationResponse object"""
    client = GoogleClient()
    result = await client.query(google_text_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message content
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0
    assert result.total_tokens > 0

    # Verify request is preserved
    assert result.request == google_text_request


@pytest.mark.asyncio
async def test_google_streaming(google_stream_request):
    """Test Google Gemini streaming returns an AsyncStream object"""
    client = GoogleClient()
    result = await client.query(google_stream_request)

    # For streaming, we should get an AsyncStream object directly
    assert isinstance(result, AsyncStream)


@pytest.mark.asyncio
async def test_google_structured_response(google_structured_request):
    """Test Google Gemini structured response returns a GenerationResponse with structured content"""
    client = GoogleClient()
    result = await client.query(google_structured_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify the parsed field contains the structured Frog object
    assert result.message.parsed is not None
    assert isinstance(result.message.parsed, Frog)
    assert hasattr(result.message.parsed, "species")
    assert hasattr(result.message.parsed, "age")
    assert hasattr(result.message.parsed, "name")
    assert hasattr(result.message.parsed, "occupation")
    assert hasattr(result.message.parsed, "color")
    assert hasattr(result.message.parsed, "legs")
    assert hasattr(result.message.parsed, "continent")

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0


@pytest.mark.asyncio
async def test_google_image_analysis(google_image_analysis_request):
    """Test Google Gemini image analysis (vision) capability"""
    client = GoogleClient()
    result = await client.query(google_image_analysis_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message content (should describe the image)
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0

    # Verify request is preserved
    assert result.request == google_image_analysis_request


@pytest.mark.asyncio
async def test_google_audio_analysis(google_audio_input_request):
    """Test Google Gemini audio analysis (audio recognition) capability"""
    client = GoogleClient()
    result = await client.query(google_audio_input_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message content (should transcribe/describe the audio)
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0

    # Verify request is preserved
    assert result.request == google_audio_input_request


@pytest.mark.asyncio
async def test_google_metadata_structure(google_text_request):
    """Test that Google Gemini responses have proper metadata structure"""
    client = GoogleClient()
    result = await client.query(google_text_request)

    # Verify metadata structure
    assert hasattr(result.metadata, "duration")
    assert hasattr(result.metadata, "model_slug")
    assert hasattr(result.metadata, "input_tokens")
    assert hasattr(result.metadata, "output_tokens")
    assert hasattr(result.metadata, "stop_reason")
    assert hasattr(result.metadata, "timestamp")

    # Verify metadata types and values
    assert isinstance(result.metadata.duration, (int, float))
    assert result.metadata.duration > 0
    assert isinstance(result.metadata.model_slug, str)
    assert len(result.metadata.model_slug) > 0
    assert isinstance(result.metadata.input_tokens, int)
    assert isinstance(result.metadata.output_tokens, int)
    assert result.metadata.stop_reason is not None


@pytest.fixture
def google_image_generation_request():
    """Image generation request for Google Gemini (Imagen)"""
    user_message = UserMessage(content="A portrait of a sheepadoodle wearing a cape")
    messages = [user_message]
    model = "imagen-3.0-generate-002"
    params = GenerationParams(model=model, output_type="image")
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def google_audio_generation_request():
    """Audio generation (TTS) request for Google Gemini"""
    user_message = UserMessage(content="Hello from Google Gemini text to speech.")
    messages = [user_message]
    model = "gemini-2.5-flash-preview-tts"
    params = GenerationParams(model=model, output_type="audio")
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.mark.asyncio
async def test_google_image_generation(google_image_generation_request):
    """Test Google Imagen image generation"""
    client = GoogleClient()
    result = await client.query(google_image_generation_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message contains image data
    assert result.message is not None
    assert result.message.images is not None
    assert isinstance(result.message.images, list)
    assert len(result.message.images) > 0

    # Verify the first image has either URL or b64_json
    first_image = result.message.images[0]
    assert hasattr(first_image, "url") or hasattr(first_image, "b64_json")
    assert first_image.url is not None or first_image.b64_json is not None

    # Verify request is preserved
    assert result.request == google_image_generation_request


@pytest.mark.asyncio
async def test_google_audio_generation(google_audio_generation_request):
    """Test Google Gemini audio generation (TTS)"""
    client = GoogleClient()
    result = await client.query(google_audio_generation_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message contains audio data (base64 encoded)
    assert result.message is not None
    assert result.message.content is not None
    assert isinstance(result.message.content, str)
    assert len(result.message.content) > 0

    # The content should be base64-encoded audio
    # Basic check: base64 strings are typically much longer than plain text
    assert len(result.message.content) > 1000

    # Verify request is preserved
    assert result.request == google_audio_generation_request


####################
# Ollama Fixtures
####################


@pytest.fixture
def ollama_text_request():
    """Basic text generation request for Ollama"""
    user_message = UserMessage(content="Hello, how are you?")
    messages = [user_message]
    model = "llama3.1:latest"
    params = GenerationParams(model=model)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def ollama_stream_request():
    """Streaming text generation request for Ollama"""
    user_message = UserMessage(content="Tell me a story about a brave knight.")
    messages = [user_message]
    model = "llama3.1:latest"
    params = GenerationParams(model=model, stream=True)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def ollama_structured_request():
    """Structured response request for Ollama"""
    user_message = UserMessage(
        content="Create a frog to delight me.",
    )
    messages = [user_message]
    model = "llama3.1:latest"
    params = GenerationParams(model=model, response_model=Frog)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


####################
# Ollama Tests
####################


@pytest.mark.asyncio
async def test_ollama_text_generation(ollama_text_request):
    """Test Ollama text generation returns a GenerationResponse object"""
    client = OllamaClient()
    result = await client.query(ollama_text_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message content
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0
    assert result.total_tokens > 0

    # Verify request is preserved
    assert result.request == ollama_text_request


@pytest.mark.asyncio
async def test_ollama_streaming(ollama_stream_request):
    """Test Ollama streaming returns an AsyncStream object"""
    client = OllamaClient()
    result = await client.query(ollama_stream_request)

    # For streaming, we should get an AsyncStream object directly
    assert isinstance(result, AsyncStream)


@pytest.mark.asyncio
async def test_ollama_structured_response(ollama_structured_request):
    """Test Ollama structured response returns a GenerationResponse with structured content"""
    client = OllamaClient()
    result = await client.query(ollama_structured_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify the parsed field contains the structured Frog object
    assert result.message.parsed is not None
    assert isinstance(result.message.parsed, Frog)
    assert hasattr(result.message.parsed, "species")
    assert hasattr(result.message.parsed, "age")
    assert hasattr(result.message.parsed, "name")
    assert hasattr(result.message.parsed, "occupation")
    assert hasattr(result.message.parsed, "color")
    assert hasattr(result.message.parsed, "legs")
    assert hasattr(result.message.parsed, "continent")

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0


@pytest.mark.asyncio
async def test_ollama_metadata_structure(ollama_text_request):
    """Test that Ollama responses have proper metadata structure"""
    client = OllamaClient()
    result = await client.query(ollama_text_request)

    # Verify metadata structure
    assert hasattr(result.metadata, "duration")
    assert hasattr(result.metadata, "model_slug")
    assert hasattr(result.metadata, "input_tokens")
    assert hasattr(result.metadata, "output_tokens")
    assert hasattr(result.metadata, "stop_reason")
    assert hasattr(result.metadata, "timestamp")

    # Verify metadata types and values
    assert isinstance(result.metadata.duration, (int, float))
    assert result.metadata.duration > 0
    assert isinstance(result.metadata.model_slug, str)
    assert len(result.metadata.model_slug) > 0
    assert isinstance(result.metadata.input_tokens, int)
    assert isinstance(result.metadata.output_tokens, int)
    assert result.metadata.stop_reason is not None


####################
# Perplexity Fixtures
####################

PPLX_FIXTURES_DIR = Path(__file__).parent / "fixtures"


def load_pplx_fixture(name: str) -> dict:
    """Load a Perplexity Agent API response fixture from tests/fixtures/."""
    with open(PPLX_FIXTURES_DIR / name) as f:
        return json.load(f)


@pytest.fixture
def pplx_env(monkeypatch):
    """Dummy Perplexity API key so PerplexityClient() can be constructed."""
    monkeypatch.setenv("PERPLEXITY_API_KEY", "test-key")


def make_pplx_request(
    model: str = "fast",
    messages: list | None = None,
    client_params: dict | None = None,
    response_model=None,
    output_type: str = "text",
    stream: bool = False,
    system: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
) -> GenerationRequest:
    """Build a GenerationRequest for Perplexity unit tests."""
    if messages is None:
        messages = [UserMessage(content="What is the capital of France?")]
    params = GenerationParams(
        model=model,
        output_type=output_type,
        client_params=client_params,
        response_model=response_model,
        stream=stream,
        system=system,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


def make_mock_client(
    fixture: dict, status: int = 200
) -> tuple[PerplexityClient, dict]:
    """
    PerplexityClient wired to an in-memory httpx transport that returns
    `fixture`. Captured request details land in the returned dict.
    """
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        return httpx.Response(status, json=fixture)

    client = PerplexityClient()
    client._client = httpx.AsyncClient(
        base_url="https://api.perplexity.ai",
        headers={"Authorization": "Bearer test-key"},
        transport=httpx.MockTransport(handler),
    )
    return client, captured


class Mountain(BaseModel):
    """Nested-model fixture schema (exercises $defs in json_schema output)."""

    name: str
    elevation_m: int


class MountainList(BaseModel):
    mountains: list[Mountain]


def test_perplexity_fixtures_load():
    """The three Agent API fixtures load and have the expected shapes."""
    text = load_pplx_fixture("perplexity_agent_text.json")
    assert text["status"] == "completed"
    assert text["output"][0]["type"] == "search_results"
    assert text["output"][1]["type"] == "message"
    assert text["output"][1]["content"][0]["type"] == "output_text"
    assert "output_text" not in text  # no top-level convenience field

    structured = load_pplx_fixture("perplexity_agent_json_schema.json")
    assert structured["status"] == "completed"
    msg_text = structured["output"][1]["content"][0]["text"]
    assert json.loads(msg_text)["mountains"][0]["name"] == "Mount Elbrus"

    error = load_pplx_fixture("perplexity_agent_error_400.json")
    assert error["error"]["message"]


def test_perplexity_payload_full_body():
    """PerplexityPayload carries the Agent API request body fields."""
    payload = PerplexityPayload(
        preset="fast",
        input="What is the capital of France?",
        instructions="You are terse.",
        temperature=0.3,
        top_p=0.9,
        max_output_tokens=500,
        tools=[
            {
                "type": "web_search",
                "filters": {"search_domain_filter": ["example.com"]},
            }
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "X", "schema": {}},
        },
    )
    body = payload.model_dump(exclude_none=True)
    assert body["preset"] == "fast"
    assert body["input"] == "What is the capital of France?"
    assert body["instructions"] == "You are terse."
    assert body["temperature"] == 0.3
    assert body["top_p"] == 0.9
    assert body["max_output_tokens"] == 500
    assert "max_tokens" not in body
    assert body["tools"][0]["type"] == "web_search"
    assert body["tools"][0]["filters"]["search_domain_filter"] == ["example.com"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["name"] == "X"


def test_perplexity_payload_minimal_body():
    """Only preset and input are required; everything else is optional."""
    payload = PerplexityPayload(preset="low", input="hi")
    body = payload.model_dump(exclude_none=True)
    assert body == {"preset": "low", "input": "hi"}


def test_perplexity_preset_map_all_nines():
    """All 9 model names map to the 5 Agent API presets (AC3, AC9)."""
    assert PRESET_MAP == {
        "fast": "fast",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "sonar": "fast",
        "sonar-pro": "fast",
        "sonar-reasoning": "low",
        "sonar-deep-research": "high",
    }


def test_perplexity_preset_map_unknown_model(pplx_env):
    """A name outside the 9 is rejected with a clear ValueError."""
    client = PerplexityClient()
    request = make_pplx_request(model="llama-3.1-sonar-small-128k-online")
    with pytest.raises(ValueError, match="Unknown Perplexity model"):
        client._convert_request(request)


def test_perplexity_body_single_user_string(pplx_env):
    """Single plain user message, no system -> input is a plain string."""
    client = PerplexityClient()
    payload = client._convert_request(make_pplx_request(model="fast"))
    body = payload.model_dump(exclude_none=True)
    assert body == {
        "preset": "fast",
        "input": "What is the capital of France?",
    }


def test_perplexity_body_params_system_instructions(pplx_env):
    """params.system -> top-level instructions; input becomes an item array."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(model="fast", system="You are a helpful assistant.")
    )
    body = payload.model_dump(exclude_none=True)
    assert body == {
        "preset": "fast",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": "What is the capital of France?",
            }
        ],
        "instructions": "You are a helpful assistant.",
    }


def test_perplexity_body_history_system_message(pplx_env):
    """A SystemMessage in the history also maps to instructions."""
    client = PerplexityClient()
    request = make_pplx_request(
        model="fast",
        messages=[
            SystemMessage(content="You are terse."),
            UserMessage(content="What is the capital of France?"),
        ],
    )
    payload = client._convert_request(request)
    body = payload.model_dump(exclude_none=True)
    assert body["instructions"] == "You are terse."
    assert body["input"] == [
        {"type": "message", "role": "user", "content": "What is the capital of France?"}
    ]
    assert body["preset"] == "fast"


def test_perplexity_body_system_and_history_combined(pplx_env):
    """params.system wins; history system messages append after it."""
    client = PerplexityClient()
    request = make_pplx_request(
        model="fast",
        system="A",
        messages=[
            SystemMessage(content="B"),
            UserMessage(content="What is the capital of France?"),
        ],
    )
    payload = client._convert_request(request)
    assert payload.instructions == "A\nB"


def test_perplexity_body_history_items(pplx_env):
    """Multi-turn history -> input array of typed message items."""
    client = PerplexityClient()
    request = make_pplx_request(
        model="fast",
        messages=[
            UserMessage(content="Hi"),
            AssistantMessage(content="Hello!"),
            UserMessage(content="What is 2+2?"),
        ],
    )
    payload = client._convert_request(request)
    assert payload.instructions is None
    assert payload.input == [
        {"type": "message", "role": "user", "content": "Hi"},
        {"type": "message", "role": "assistant", "content": "Hello!"},
        {"type": "message", "role": "user", "content": "What is 2+2?"},
    ]


def test_perplexity_body_only_system_raises(pplx_env):
    """A request with only system messages has nothing to send."""
    client = PerplexityClient()
    request = make_pplx_request(
        model="fast", messages=[SystemMessage(content="only system")]
    )
    with pytest.raises(ValueError, match="no user or assistant messages"):
        client._convert_request(request)


def test_perplexity_body_domain_filter(pplx_env):
    """search_domain_filter -> web_search tool entry (AC5)."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(
            model="fast",
            client_params={"search_domain_filter": ["example.com"]},
        )
    )
    assert payload.tools == [
        {"type": "web_search", "filters": {"search_domain_filter": ["example.com"]}}
    ]


def test_perplexity_body_recency_filter(pplx_env):
    """search_recency_filter -> web_search tool entry."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(
            model="fast", client_params={"search_recency_filter": "month"}
        )
    )
    assert payload.tools == [
        {"type": "web_search", "filters": {"search_recency_filter": "month"}}
    ]


def test_perplexity_body_domain_and_recency(pplx_env):
    """Both filters merge into one web_search tool entry."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(
            model="fast",
            client_params={
                "search_domain_filter": ["a.com"],
                "search_recency_filter": "week",
            },
        )
    )
    assert payload.tools == [
        {
            "type": "web_search",
            "filters": {
                "search_domain_filter": ["a.com"],
                "search_recency_filter": "week",
            },
        }
    ]


def test_perplexity_body_return_citations_ignored(pplx_env):
    """return_citations is accepted but ignored; search always returns."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(model="fast", client_params={"return_citations": True})
    )
    body = payload.model_dump(exclude_none=True)
    assert "return_citations" not in body
    assert "tools" not in body


def test_perplexity_body_invalid_client_param(pplx_env):
    """Unknown client_params keys are still rejected."""
    client = PerplexityClient()
    request = make_pplx_request(model="fast", client_params={"bogus": 1})
    with pytest.raises(ValueError, match="Invalid client_param 'bogus'"):
        client._convert_request(request)


def test_perplexity_body_max_output_tokens_rename(pplx_env):
    """DTO max_tokens -> API max_output_tokens (AC: rename)."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(model="fast", temperature=0.3, top_p=0.9, max_tokens=500)
    )
    body = payload.model_dump(exclude_none=True)
    assert body["max_output_tokens"] == 500
    assert "max_tokens" not in body
    assert body["temperature"] == 0.3
    assert body["top_p"] == 0.9


def test_perplexity_body_structured_response_format(pplx_env):
    """structured_response -> json_schema response_format from response_model."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(
            model="fast",
            response_model=Frog,
            output_type="structured_response",
        )
    )
    rf = payload.response_format
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "Frog"
    assert rf["json_schema"]["schema"] == Frog.model_json_schema()
    assert "strict" not in rf["json_schema"]


def test_perplexity_body_structured_nested_no_strict(pplx_env):
    """Nested models emit $defs; strict is omitted (strict would reject them)."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(
            model="fast",
            response_model=MountainList,
            output_type="structured_response",
        )
    )
    schema = payload.response_format["json_schema"]["schema"]
    assert "$defs" in schema
    assert "strict" not in payload.response_format["json_schema"]


def test_perplexity_stream_not_implemented(pplx_env):
    """stream=True -> NotImplementedError with a clear message."""
    client = PerplexityClient()
    with pytest.raises(NotImplementedError, match="Streaming is not supported"):
        client._convert_request(make_pplx_request(model="fast", stream=True))


def test_perplexity_adapter_text_item():
    """User/assistant messages become typed Agent API input items."""
    item = convert_message_to_perplexity(UserMessage(content="Hi"))
    assert item == {"type": "message", "role": "user", "content": "Hi"}
    item = convert_message_to_perplexity(AssistantMessage(content="Hello!"))
    assert item == {"type": "message", "role": "assistant", "content": "Hello!"}


def test_perplexity_adapter_text_content_blocks():
    """TextContent blocks are joined; plain strings pass through."""
    msg = UserMessage(
        content=[TextContent(text="part one"), TextContent(text="part two")]
    )
    assert message_text(msg) == "part one\npart two"
    assert message_text(UserMessage(content="plain")) == "plain"


def test_perplexity_adapter_system_rejected():
    """System messages map to instructions, not input items."""
    with pytest.raises(ValueError, match="instructions"):
        convert_message_to_perplexity(SystemMessage(content="sys"))


def test_perplexity_adapter_non_text_rejected():
    """Image/audio content blocks raise (Agent API input is text-only)."""
    msg = UserMessage(
        content=[
            TextContent(text="look"),
            ImageContent(url="https://example.com/cat.png"),
        ]
    )
    with pytest.raises(ValueError, match="text-only"):
        convert_message_to_perplexity(msg)


def test_perplexity_client_init_httpx(pplx_env):
    """Client init builds an httpx.AsyncClient with Bearer auth + 600s timeout."""
    client = PerplexityClient()
    assert isinstance(client._client, httpx.AsyncClient)
    assert str(client._client.base_url) == "https://api.perplexity.ai"
    assert client._client.headers["authorization"] == "Bearer test-key"
    assert client._client.timeout.read == 600.0


def test_perplexity_missing_key_raises(monkeypatch):
    """Missing PERPLEXITY_API_KEY -> the existing ValueError."""
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    with pytest.raises(
        ValueError, match="PERPLEXITY_API_KEY environment variable not set"
    ):
        PerplexityClient()


@pytest.mark.asyncio
async def test_perplexity_text_generation(pplx_env):
    """Text path: POST /v1/agent, answer + citations + usage + stop reason."""
    client, captured = make_mock_client(
        load_pplx_fixture("perplexity_agent_text.json")
    )
    result = await client.query(make_pplx_request(model="fast"))

    # Request: POST /v1/agent with Bearer auth and the exact body
    assert captured["request"].url.path == "/v1/agent"
    assert captured["request"].headers["authorization"] == "Bearer test-key"
    sent = json.loads(captured["request"].content)
    assert sent == {"preset": "fast", "input": "What is the capital of France?"}

    # Answer = message item's content[].text (no top-level output_text field)
    assert isinstance(result, GenerationResponse)
    assert result.message.content == "Paris is the capital of France.[1]"
    assert result.message.metadata["provider"] == "perplexity"

    # Citations: 10 unique, exactly {title, url, source, date}
    citations = result.message.metadata["citations"]
    assert len(citations) == 10
    for citation in citations:
        assert set(citation.keys()) == {"title", "url", "source", "date"}
    assert citations[0] == {
        "title": "France | History, Maps, Flag, Population, Cities, Capital, & ...",
        "url": "https://www.britannica.com/place/France",
        "source": "web",
        "date": "2026-06-10",
    }
    assert citations[2]["date"] == ""  # fixture result index 2 has null date

    # Usage + metadata (model_slug = requested name, not the underlying model)
    # NOTE: ResponseMetadata has no total_tokens field (spec: domain types
    # unchanged) — do not assert on it.
    assert result.metadata.input_tokens == 3015
    assert result.metadata.output_tokens == 13
    assert result.metadata.model_slug == "fast"
    assert result.metadata.stop_reason == StopReason.STOP


@pytest.mark.asyncio
async def test_perplexity_alias_sonar_preset_and_slug(pplx_env):
    """sonar alias sends preset=fast and keeps model_slug=sonar (AC2 unit)."""
    client, captured = make_mock_client(
        load_pplx_fixture("perplexity_agent_text.json")
    )
    result = await client.query(make_pplx_request(model="sonar"))
    sent = json.loads(captured["request"].content)
    assert sent["preset"] == "fast"
    assert result.metadata.model_slug == "sonar"


@pytest.mark.asyncio
async def test_perplexity_citations_flatten_and_dedupe(pplx_env):
    """Multiple search items (incl. web_search type) flatten + dedupe by URL."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["output"].insert(
        1,
        {
            "type": "web_search",
            "queries": ["second step"],
            "results": [
                {
                    "title": "Dup",
                    "url": "https://www.britannica.com/place/France",
                    "date": "2026-06-10",
                    "source": "web",
                },
                {
                    "title": "New",
                    "url": "https://new.example.com/paris",
                    "date": "2026-01-01",
                    "source": "web",
                },
            ],
        },
    )
    client, _ = make_mock_client(fixture)
    result = await client.query(make_pplx_request(model="fast"))
    citations = result.message.metadata["citations"]
    urls = [c["url"] for c in citations]
    assert len(urls) == len(set(urls)) == 11  # 10 + 1 new; dup dropped
    assert urls.count("https://www.britannica.com/place/France") == 1


@pytest.mark.asyncio
async def test_perplexity_4xx_error_includes_api_message(pplx_env):
    """400 body -> ValueError with the API's error.message (AC8)."""
    client, _ = make_mock_client(
        load_pplx_fixture("perplexity_agent_error_400.json"), status=400
    )
    with pytest.raises(
        ValueError, match=r"Perplexity API error \(400\): Unknown preset"
    ):
        await client.query(make_pplx_request(model="fast"))


@pytest.mark.asyncio
async def test_perplexity_status_failed_raises(pplx_env):
    """status=failed -> ValueError carrying the API error message."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["status"] = "failed"
    fixture["error"] = {"code": "server_error", "message": "Internal error"}
    client, _ = make_mock_client(fixture)
    with pytest.raises(ValueError, match="Internal error"):
        await client.query(make_pplx_request(model="fast"))


@pytest.mark.asyncio
async def test_perplexity_incomplete_max_output_tokens_maps_to_length(pplx_env):
    """incomplete + max_output_tokens -> StopReason.LENGTH, partial answer kept."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["status"] = "incomplete"
    fixture["incomplete_details"] = {"reason": "max_output_tokens"}
    client, _ = make_mock_client(fixture)
    result = await client.query(make_pplx_request(model="fast"))
    assert result.metadata.stop_reason == StopReason.LENGTH
    assert result.message.content == "Paris is the capital of France.[1]"


@pytest.mark.asyncio
async def test_perplexity_incomplete_other_reason_maps_to_error(pplx_env):
    """incomplete with any other reason -> StopReason.ERROR."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["status"] = "incomplete"
    fixture["incomplete_details"] = {"reason": "content_filter"}
    client, _ = make_mock_client(fixture)
    result = await client.query(make_pplx_request(model="fast"))
    assert result.metadata.stop_reason == StopReason.ERROR


@pytest.mark.asyncio
async def test_perplexity_no_message_item_raises(pplx_env):
    """No assistant message item -> clear error (mirrors headwater EMPTY pattern)."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["output"] = [i for i in fixture["output"] if i["type"] != "message"]
    client, _ = make_mock_client(fixture)
    with pytest.raises(ValueError, match="no assistant message"):
        await client.query(make_pplx_request(model="fast"))


@pytest.mark.asyncio
async def test_perplexity_empty_answer_raises(pplx_env):
    """Whitespace-only answer text -> clear error."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["output"][1]["content"][0]["text"] = "   "
    client, _ = make_mock_client(fixture)
    with pytest.raises(ValueError, match="empty text"):
        await client.query(make_pplx_request(model="fast"))


@pytest.mark.asyncio
async def test_perplexity_structured_response(pplx_env):
    """Structured path: json_schema body, parsed model instance, citations kept."""
    client, captured = make_mock_client(
        load_pplx_fixture("perplexity_agent_json_schema.json")
    )
    request = make_pplx_request(
        model="fast",
        messages=[
            UserMessage(
                content="List the two tallest mountains in Europe by elevation."
            )
        ],
        response_model=MountainList,
        output_type="structured_response",
    )
    result = await client.query(request)

    # Request carried the native json_schema response_format (no strict)
    sent = json.loads(captured["request"].content)
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["response_format"]["json_schema"]["name"] == "MountainList"
    assert "$defs" in sent["response_format"]["json_schema"]["schema"]
    assert "strict" not in sent["response_format"]["json_schema"]

    # Parsed into the Pydantic model (nested $defs schema round-trips)
    assert isinstance(result.message.parsed, MountainList)
    assert result.message.parsed.mountains[0].name == "Mount Elbrus"
    assert result.message.parsed.mountains[0].elevation_m == 5642
    assert result.message.parsed.mountains[1].name == "Dykh-Tau"
    assert result.message.parsed.mountains[1].elevation_m == 5205

    # Content holds the raw JSON text; citations metadata still attached
    assert isinstance(result.message.content, str)
    assert (
        json.loads(result.message.content)["mountains"][1]["name"] == "Dykh-Tau"
    )
    assert result.message.metadata["provider"] == "perplexity"
    assert result.message.metadata["citations"][0]["url"] == (
        "https://visiteurope.com/experiences/tallest-peaks-europe"
    )
    assert result.metadata.input_tokens == 5054
    assert result.metadata.output_tokens == 43
    assert result.metadata.model_slug == "fast"
    assert result.metadata.stop_reason == StopReason.STOP


@pytest.mark.asyncio
async def test_perplexity_structured_loose_parse_rescue(pplx_env):
    """Prose-wrapped JSON is rescued by first-{ to last-} extraction (AC7)."""
    fixture = load_pplx_fixture("perplexity_agent_json_schema.json")
    raw = fixture["output"][1]["content"][0]["text"]
    fixture["output"][1]["content"][0]["text"] = (
        f"Sure! Here are the two tallest mountains in Europe:\n{raw}\n"
        "Let me know if you need anything else."
    )
    client, _ = make_mock_client(fixture)
    request = make_pplx_request(
        model="fast",
        messages=[
            UserMessage(
                content="List the two tallest mountains in Europe by elevation."
            )
        ],
        response_model=MountainList,
        output_type="structured_response",
    )
    result = await client.query(request)
    assert isinstance(result.message.parsed, MountainList)
    assert result.message.parsed.mountains[0].name == "Mount Elbrus"


@pytest.mark.asyncio
async def test_perplexity_structured_unresolvable_raises_with_raw_text(pplx_env):
    """Unresolvable text -> ValueError containing the raw text (AC7)."""
    fixture = load_pplx_fixture("perplexity_agent_json_schema.json")
    fixture["output"][1]["content"][0]["text"] = "I cannot produce JSON for that."
    client, _ = make_mock_client(fixture)
    request = make_pplx_request(
        model="fast",
        messages=[
            UserMessage(
                content="List the two tallest mountains in Europe by elevation."
            )
        ],
        response_model=MountainList,
        output_type="structured_response",
    )
    with pytest.raises(ValueError, match="I cannot produce JSON for that"):
        await client.query(request)


def test_perplexity_structured_requires_response_model(pplx_env):
    """structured_response without a response_model -> ValueError pre-flight."""
    client, _ = make_mock_client(
        load_pplx_fixture("perplexity_agent_json_schema.json")
    )
    request = make_pplx_request(model="fast", output_type="structured_response")
    with pytest.raises(
        ValueError, match="structured_response requires a response_model"
    ):
        client._convert_request(request)


def test_perplexity_models_json_block():
    """models.json perplexity block = 5 first-class presets + 4 aliases (AC9 data)."""
    models = ModelStore.models()
    assert models["perplexity"] == [
        "fast",
        "low",
        "medium",
        "high",
        "xhigh",
        "sonar",
        "sonar-pro",
        "sonar-reasoning",
        "sonar-deep-research",
    ]


@pytest.mark.parametrize(
    "name",
    [
        "fast",
        "low",
        "medium",
        "high",
        "xhigh",
        "sonar",
        "sonar-pro",
        "sonar-reasoning",
        "sonar-deep-research",
    ],
)
def test_perplexity_modelstore_dispatches_to_client(pplx_env, name):
    """Every one of the 9 names dispatches to PerplexityClient (AC3)."""
    client = ModelStore.get_client(name, "sdk")
    assert isinstance(client, PerplexityClient)


def test_perplexity_cli_help_strings():
    """Query/batch help text says 'Perplexity models', not 'sonar models'."""
    from conduit.apps.cli.commands.base_commands import BaseCommands
    from conduit.apps.cli.commands.batch_commands import batch_command

    base = BaseCommands()
    query_cmd = next(c for c in base._commands if c.name == "query")
    citations_opt = next(o for o in query_cmd.params if o.name == "citations")
    assert (
        citations_opt.help
        == "Print citations (Perplexity models; Google Gemini models via grounding)."
    )
    domain_opt = next(o for o in query_cmd.params if o.name == "domain")
    assert (
        domain_opt.help
        == "Restrict Perplexity search to this domain (repeatable; Perplexity models only)."
    )
    batch_citations = next(
        o for o in batch_command.params if o.name == "citations"
    )
    assert (
        batch_citations.help
        == "Enable web grounding and include citations (Perplexity models; Google Gemini models)."
    )


PPLX_LIVE_KEY_SET = bool(os.environ.get("PERPLEXITY_API_KEY"))


@pytest.mark.skipif(
    not PPLX_LIVE_KEY_SET, reason="PERPLEXITY_API_KEY not set"
)
@pytest.mark.asyncio
async def test_perplexity_live_text():
    """LIVE (1 call, costs credits): fast text query -> answer + citations."""
    client = PerplexityClient()
    result = await client.query(make_pplx_request(model="fast"))
    assert isinstance(result, GenerationResponse)
    assert isinstance(result.message.content, str)
    assert len(result.message.content) > 0
    assert result.message.metadata["provider"] == "perplexity"
    citations = result.message.metadata["citations"]
    assert isinstance(citations, list)
    for citation in citations:
        assert set(citation.keys()) == {"title", "url", "source", "date"}
    assert result.metadata.model_slug == "fast"


@pytest.mark.skipif(
    not PPLX_LIVE_KEY_SET, reason="PERPLEXITY_API_KEY not set"
)
@pytest.mark.asyncio
async def test_perplexity_live_structured():
    """LIVE (1 call, costs credits): fast structured query -> parsed model."""
    client = PerplexityClient()
    request = make_pplx_request(
        model="fast",
        messages=[
            UserMessage(
                content="List the two tallest mountains in Europe by "
                "elevation. Reply with JSON only."
            )
        ],
        response_model=MountainList,
        output_type="structured_response",
    )
    result = await client.query(request)
    assert isinstance(result.message.parsed, MountainList)
    assert len(result.message.parsed.mountains) >= 2
    for mountain in result.message.parsed.mountains:
        assert isinstance(mountain.name, str) and mountain.name


@pytest.mark.skipif(
    not PPLX_LIVE_KEY_SET, reason="PERPLEXITY_API_KEY not set"
)
@pytest.mark.asyncio
async def test_perplexity_live_alias_sonar():
    """LIVE (1 call, costs credits): sonar alias works end-to-end (AC2)."""
    client = PerplexityClient()
    result = await client.query(make_pplx_request(model="sonar"))
    assert isinstance(result, GenerationResponse)
    assert len(result.message.content) > 0
    assert result.metadata.model_slug == "sonar"


# --- end of Perplexity section ---


####################
# Anthropic Fixtures
####################


@pytest.fixture
def anthropic_text_request():
    """Basic text generation request for Anthropic"""
    user_message = UserMessage(content="Hello, how are you?")
    messages = [user_message]
    model = "claude-3-5-sonnet-20241022"
    params = GenerationParams(model=model)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def anthropic_system_message_request():
    """Request with system message for Anthropic (tests system message extraction)"""
    system_message = SystemMessage(content="You are a helpful assistant.")
    user_message = UserMessage(content="What is the capital of France?")
    messages = [system_message, user_message]
    model = "claude-3-5-sonnet-20241022"
    params = GenerationParams(model=model)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def anthropic_stream_request():
    """Streaming text generation request for Anthropic"""
    user_message = UserMessage(content="Tell me a story about a brave knight.")
    messages = [user_message]
    model = "claude-3-5-sonnet-20241022"
    params = GenerationParams(model=model, stream=True)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def anthropic_structured_request():
    """Structured response request for Anthropic"""
    user_message = UserMessage(
        content="Create a frog to delight me.",
    )
    messages = [user_message]
    model = "claude-3-5-sonnet-20241022"
    params = GenerationParams(model=model, response_model=Frog)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


@pytest.fixture
def anthropic_image_analysis_request():
    """Image analysis request for Anthropic (vision capability)"""
    # Create a simple image message with a cat photo
    image_message = UserMessage(
        content=[
            TextContent(type="text", text="What's in this image?"),
            ImageContent(
                type="image_url",
                url="https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/1200px-Cat03.jpg",
            ),
        ]
    )
    messages = [image_message]
    model = "claude-3-5-sonnet-20241022"
    params = GenerationParams(model=model)
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


####################
# Anthropic Tests
####################


@pytest.mark.asyncio
async def test_anthropic_text_generation(anthropic_text_request):
    """Test Anthropic text generation returns a GenerationResponse object"""
    client = AnthropicClient()
    result = await client.query(anthropic_text_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message content
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0
    assert result.total_tokens > 0

    # Verify request is preserved
    assert result.request == anthropic_text_request


@pytest.mark.asyncio
async def test_anthropic_system_message_handling(anthropic_system_message_request):
    """Test that Anthropic correctly extracts and handles system messages"""
    client = AnthropicClient()
    result = await client.query(anthropic_system_message_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify the message content
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0

    # Verify request is preserved
    assert result.request == anthropic_system_message_request


@pytest.mark.asyncio
async def test_anthropic_streaming(anthropic_stream_request):
    """Test Anthropic streaming returns an AsyncStream object"""
    client = AnthropicClient()
    result = await client.query(anthropic_stream_request)

    # For streaming, we should get an AsyncStream object directly
    assert isinstance(result, AsyncStream)


@pytest.mark.asyncio
async def test_anthropic_structured_response(anthropic_structured_request):
    """Test Anthropic structured response returns a GenerationResponse with structured content"""
    client = AnthropicClient()
    result = await client.query(anthropic_structured_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify the parsed field contains the structured Frog object
    assert result.message.parsed is not None
    assert isinstance(result.message.parsed, Frog)
    assert hasattr(result.message.parsed, "species")
    assert hasattr(result.message.parsed, "age")
    assert hasattr(result.message.parsed, "name")
    assert hasattr(result.message.parsed, "occupation")
    assert hasattr(result.message.parsed, "color")
    assert hasattr(result.message.parsed, "legs")
    assert hasattr(result.message.parsed, "continent")

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0


@pytest.mark.asyncio
async def test_anthropic_image_analysis(anthropic_image_analysis_request):
    """Test Anthropic image analysis (vision) capability"""
    client = AnthropicClient()
    result = await client.query(anthropic_image_analysis_request)

    # Verify it returns a GenerationResponse object
    assert isinstance(result, GenerationResponse)

    # Verify GenerationResponse structure
    assert hasattr(result, "message")
    assert hasattr(result, "request")
    assert hasattr(result, "metadata")

    # Verify the message content (should describe the image)
    assert result.message is not None
    assert isinstance(result.content, str)
    assert len(result.content) > 0

    # Verify metadata has usage information
    assert result.metadata.input_tokens > 0
    assert result.metadata.output_tokens > 0

    # Verify request is preserved
    assert result.request == anthropic_image_analysis_request


@pytest.mark.asyncio
async def test_anthropic_metadata_structure(anthropic_text_request):
    """Test that Anthropic responses have proper metadata structure"""
    client = AnthropicClient()
    result = await client.query(anthropic_text_request)

    # Verify metadata structure
    assert hasattr(result.metadata, "duration")
    assert hasattr(result.metadata, "model_slug")
    assert hasattr(result.metadata, "input_tokens")
    assert hasattr(result.metadata, "output_tokens")
    assert hasattr(result.metadata, "stop_reason")
    assert hasattr(result.metadata, "timestamp")

    # Verify metadata types and values
    assert isinstance(result.metadata.duration, (int, float))
    assert result.metadata.duration > 0
    assert isinstance(result.metadata.model_slug, str)
    assert len(result.metadata.model_slug) > 0
    assert isinstance(result.metadata.input_tokens, int)
    assert isinstance(result.metadata.output_tokens, int)
    assert result.metadata.stop_reason is not None


####################
# OpenRouter Fixtures
####################


OPENROUTER_LIVE_KEY_SET = bool(os.environ.get("OPENROUTER_API_KEY"))


@pytest.fixture
def openrouter_env(monkeypatch):
    """Dummy OpenRouter API key; clears attribution overrides so defaults apply."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("OPENROUTER_APP_TITLE", raising=False)
    monkeypatch.delenv("OPENROUTER_SITE_URL", raising=False)


def load_openrouter_fixture(name: str) -> dict:
    """Load an OpenRouter (OpenAI-spec) response fixture from tests/fixtures/."""
    with open(PPLX_FIXTURES_DIR / name) as f:
        return json.load(f)


def make_openrouter_request(
    model: str = "openrouter:mimo-v2.5",
    messages: list | None = None,
    response_model=None,
    output_type: str = "text",
    stream: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    tool_registry=None,
) -> GenerationRequest:
    """Build a GenerationRequest for OpenRouter unit tests."""
    if messages is None:
        messages = [UserMessage(content="What is the capital of France?")]
    params = GenerationParams(
        model=model,
        output_type=output_type,
        response_model=response_model,
        stream=stream,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    options = ConduitOptions(
        project_name="test",
        verbosity=Verbosity.PROGRESS,
        tool_registry=tool_registry,
    )
    return GenerationRequest(params=params, messages=messages, options=options)


def make_openrouter_mock_client(
    fixture: dict,
) -> tuple[OpenRouterClient, dict]:
    """
    OpenRouterClient wired to an in-memory httpx transport that returns
    `fixture` (an OpenAI-spec chat completion). The real _attribution_headers()
    ride along. Captured request details land in the returned dict.
    Pre-seeding the instance dict bypasses the async_client cached_property.
    """
    from openai import AsyncOpenAI

    client = OpenRouterClient()
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        return httpx.Response(200, json=fixture)

    client.__dict__["async_client"] = AsyncOpenAI(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        default_headers=client._attribution_headers(),
        http_client=httpx.AsyncClient(
            base_url="https://openrouter.ai/api/v1",
            transport=httpx.MockTransport(handler),
        ),
    )
    return client, captured


####################
# OpenRouter Tests
####################


def test_openrouter_convert_request_slug_mapping(openrouter_env):
    """openrouter:mimo-v2.5 maps to the xiaomi/mimo-v2.5 wire slug (AC5)."""
    client = OpenRouterClient()
    request = make_openrouter_request()
    payload = client._convert_request(request)
    assert payload.model == "xiaomi/mimo-v2.5"


def test_openrouter_convert_request_unknown_name_passthrough(openrouter_env):
    """Conduit names not in the map pass through verbatim (router nature)."""
    client = OpenRouterClient()
    request = make_openrouter_request(model="openrouter:some/future-model")
    payload = client._convert_request(request)
    assert payload.model == "openrouter:some/future-model"


def test_openrouter_convert_request_max_tokens(openrouter_env):
    """max_tokens is set from params; max_completion_tokens stays None (AC6)."""
    client = OpenRouterClient()
    request = make_openrouter_request(max_tokens=64)
    payload = client._convert_request(request)
    assert payload.max_tokens == 64
    assert payload.max_completion_tokens is None


def test_openrouter_convert_request_temp_top_p_passthrough(openrouter_env):
    """temperature and top_p pass through to the payload (AC7)."""
    client = OpenRouterClient()
    request = make_openrouter_request(temperature=0.3, top_p=0.9)
    payload = client._convert_request(request)
    assert payload.temperature == 0.3
    assert payload.top_p == 0.9


def test_openrouter_convert_request_tools(openrouter_env):
    """A populated tool_registry yields tools and parallel_tool_calls (AC7)."""
    from typing import Annotated
    from conduit.capabilities.tools.registry import ToolRegistry

    async def get_weather(city: Annotated[str, "The city to look up"]) -> str:
        """Get the current weather for a city."""
        return "sunny"

    # PEP 563 (module-level `from __future__ import annotations`) stores
    # annotations as strings; Tool validation reads raw annotations, so
    # materialize the real Annotated type for this test-local function.
    get_weather.__annotations__ = {"city": Annotated[str, "The city to look up"]}

    registry = ToolRegistry()
    registry.register_function(get_weather)

    client = OpenRouterClient()
    request = make_openrouter_request(tool_registry=registry)
    payload = client._convert_request(request)
    assert payload.tools is not None
    assert len(payload.tools) == 1
    assert payload.tools[0]["function"]["name"] == "get_weather"
    assert payload.parallel_tool_calls is True


def test_openrouter_convert_request_no_tools_by_default(openrouter_env):
    """No tool_registry: tools is None and parallel_tool_calls is None."""
    client = OpenRouterClient()
    request = make_openrouter_request()
    payload = client._convert_request(request)
    assert payload.tools is None
    assert payload.parallel_tool_calls is None


@pytest.mark.parametrize("output_type", ["image", "audio", "transcription"])
async def test_openrouter_query_rejects_unsupported_output_types(
    openrouter_env, output_type
):
    """image / audio / transcription raise ValueError (AC8)."""
    client = OpenRouterClient()
    request = make_openrouter_request(output_type=output_type)
    with pytest.raises(ValueError, match="Unsupported output type"):
        await client.query(request)


def test_openrouter_construction_is_lazy_without_key(monkeypatch):
    """OpenRouterClient() constructs without OPENROUTER_API_KEY (AC9)."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    client = OpenRouterClient()
    assert isinstance(client, OpenRouterClient)


def test_openrouter_async_client_missing_key_raises(monkeypatch):
    """async_client without the key raises the standard ValueError (AC9)."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    client = OpenRouterClient()
    with pytest.raises(
        ValueError, match="OPENROUTER_API_KEY environment variable not set"
    ):
        _ = client.async_client


def test_openrouter_async_client_base_url_and_title_header(openrouter_env):
    """base_url points at OpenRouter; X-OpenRouter-Title defaults (AC10)."""
    client = OpenRouterClient()
    async_client = client.async_client
    # str(base_url) carries a trailing slash on this SDK version — strip it.
    assert str(async_client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
    assert async_client.default_headers["X-OpenRouter-Title"] == "conduit"
    assert "HTTP-Referer" not in async_client.default_headers


def test_openrouter_attribution_headers_env_overrides(monkeypatch):
    """OPENROUTER_APP_TITLE / OPENROUTER_SITE_URL override the defaults."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_APP_TITLE", "conduit-plan-test")
    monkeypatch.setenv("OPENROUTER_SITE_URL", "https://brian.example.com")
    client = OpenRouterClient()
    headers = client._attribution_headers()
    assert headers["X-OpenRouter-Title"] == "conduit-plan-test"
    assert headers["HTTP-Referer"] == "https://brian.example.com"
    assert (
        client.async_client.default_headers["X-OpenRouter-Title"]
        == "conduit-plan-test"
    )
    assert (
        client.async_client.default_headers["HTTP-Referer"]
        == "https://brian.example.com"
    )


@pytest.mark.asyncio
async def test_openrouter_mock_text_path(openrouter_env):
    """
    Text path over an in-memory transport: the wire body carries the slug
    and max_tokens (not max_completion_tokens); auth + title headers ride
    along; the response parses into a GenerationResponse.
    """
    fixture = load_openrouter_fixture("openrouter_text.json")
    client, captured = make_openrouter_mock_client(fixture)
    request = make_openrouter_request(max_tokens=64)
    result = await client.query(request)

    assert isinstance(result, GenerationResponse)
    assert result.message.content == "openrouter-ok"
    assert result.metadata.model_slug == "xiaomi/mimo-v2.5"
    assert result.metadata.input_tokens == 10
    assert result.metadata.output_tokens == 5
    assert result.metadata.stop_reason == StopReason.STOP

    body = json.loads(captured["request"].content)
    assert str(captured["request"].url) == (
        "https://openrouter.ai/api/v1/chat/completions"
    )
    assert body["model"] == "xiaomi/mimo-v2.5"
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert captured["request"].headers["Authorization"] == "Bearer test-key"
    assert captured["request"].headers["X-OpenRouter-Title"] == "conduit"


def test_openrouter_models_json_block():
    """models.json has an openrouter block with the MiMo conduit name (AC12)."""
    models = ModelStore.models()
    assert models["openrouter"] == ["openrouter:mimo-v2.5"]


def test_openrouter_identify_provider():
    """openrouter:mimo-v2.5 identifies as the openrouter provider (AC3)."""
    assert ModelStore.identify_provider("openrouter:mimo-v2.5") == "openrouter"


# Snapshot of the real (unpatched) validate_model classmethod, taken at
# import time — the autouse mock_model_store_validation fixture replaces the
# class attribute with a MagicMock for the duration of each test.
_OR_REAL_VALIDATE_MODEL = ModelStore.__dict__["validate_model"].__func__


def test_openrouter_validate_model():
    """
    Real (unmocked) validate_model accepts the openrouter name (AC4).
    The autouse conftest fixture mocks ModelStore.validate_model to pass
    through, so call the real classmethod implementation directly.
    """
    assert _OR_REAL_VALIDATE_MODEL(ModelStore, "openrouter:mimo-v2.5") == (
        "openrouter:mimo-v2.5"
    )


def test_openrouter_modelstore_get_client():
    """get_client dispatches the openrouter name to OpenRouterClient (AC2)."""
    client = ModelStore.get_client("openrouter:mimo-v2.5", "sdk")
    assert isinstance(client, OpenRouterClient)


def test_openrouter_in_list_providers():
    """openrouter is a registered provider (models -p gate; AC13 pre-req)."""
    assert "openrouter" in ModelStore.list_providers()


@pytest.mark.skipif(
    not OPENROUTER_LIVE_KEY_SET, reason="OPENROUTER_API_KEY not set"
)
@pytest.mark.asyncio
async def test_openrouter_live_text():
    """LIVE (1 call, ~cents): text query via OpenRouter returns content (AC1)."""
    client = ModelStore.get_client("openrouter:mimo-v2.5", "sdk")
    assert isinstance(client, OpenRouterClient)
    request = make_openrouter_request(
        messages=[UserMessage(content="Reply with exactly: openrouter-ok")]
    )
    result = await client.query(request)
    assert isinstance(result, GenerationResponse)
    assert isinstance(result.message.content, str)
    assert result.message.content.strip() == "openrouter-ok"
    # OpenRouter reports the served slug (may carry a date suffix).
    assert result.metadata.model_slug.startswith("xiaomi/mimo")


@pytest.mark.skipif(
    not OPENROUTER_LIVE_KEY_SET, reason="OPENROUTER_API_KEY not set"
)
@pytest.mark.asyncio
async def test_openrouter_live_structured():
    """LIVE (1 call, ~cents): structured query returns a parsed Frog (AC11)."""
    client = OpenRouterClient()
    request = make_openrouter_request(
        messages=[
            UserMessage(content="Create a frog to delight me.")
        ],
        response_model=Frog,
        output_type="structured_response",
    )
    result = await client.query(request)
    assert isinstance(result.message.parsed, Frog)
    assert isinstance(result.message.parsed.name, str)


####################
# Alphablue Fixtures
####################


def _alphablue_probe(timeout: float = 2.0) -> bool:
    """
    True if the LiteLLM proxy is reachable (any HTTP response, including 500);
    False on connection error / timeout (host down). A reachable-but-500
    endpoint counts as reachable — the live tests then FAIL deliberately to
    surface the known LiteLLM 500 issue (spec: never weaken the assertion).
    """
    try:
        httpx.get("http://172.16.0.2:8086/v1/models", timeout=timeout)
        return True
    except httpx.HTTPError:
        return False


# Computed once at collection time. A down host is a fast connection-refused
# (skip); a reachable host returns quickly (run the live tests).
ALPHABLUE_LIVE_REACHABLE = _alphablue_probe()


@pytest.fixture
def alphablue_env(monkeypatch):
    """Clear ALPHABLUE_API_KEY so the client's dummy-key default ('not-needed') applies."""
    monkeypatch.delenv("ALPHABLUE_API_KEY", raising=False)


def load_alphablue_fixture(name: str) -> dict:
    """Load an Alphablue (OpenAI-spec) response fixture from tests/fixtures/."""
    with open(PPLX_FIXTURES_DIR / name) as f:
        return json.load(f)


def make_alphablue_request(
    model: str = "alphablue:alphablue",
    messages: list | None = None,
    response_model=None,
    output_type: str = "text",
    stream: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    tool_registry=None,
) -> GenerationRequest:
    """Build a GenerationRequest for Alphablue unit tests."""
    if messages is None:
        messages = [UserMessage(content="What is the capital of France?")]
    params = GenerationParams(
        model=model,
        output_type=output_type,
        response_model=response_model,
        stream=stream,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    options = ConduitOptions(
        project_name="test",
        verbosity=Verbosity.PROGRESS,
        tool_registry=tool_registry,
    )
    return GenerationRequest(params=params, messages=messages, options=options)


def make_alphablue_mock_client(
    fixture: dict,
) -> tuple[AlphablueClient, dict]:
    """
    AlphablueClient wired to an in-memory httpx transport that returns
    `fixture` (an OpenAI-spec chat completion). Captured request details land
    in the returned dict. Pre-seeding the instance dict bypasses the
    async_client cached_property. (No attribution headers — LAN endpoint.)
    """
    from openai import AsyncOpenAI

    client = AlphablueClient()
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        return httpx.Response(200, json=fixture)

    client.__dict__["async_client"] = AsyncOpenAI(
        api_key="not-needed",
        base_url="http://172.16.0.2:8086/v1",
        http_client=httpx.AsyncClient(
            base_url="http://172.16.0.2:8086/v1",
            transport=httpx.MockTransport(handler),
        ),
    )
    return client, captured


####################
# Alphablue Tests
####################


def test_alphablue_convert_request_mapping(alphablue_env):
    """alphablue:alphablue maps to the 'alphablue' wire ID (AC5)."""
    client = AlphablueClient()
    request = make_alphablue_request()
    payload = client._convert_request(request)
    assert payload.model == "alphablue"


def test_alphablue_convert_request_unknown_name_passthrough(alphablue_env):
    """Conduit names not in the map pass through verbatim (router nature, AC5)."""
    client = AlphablueClient()
    request = make_alphablue_request(model="alphablue:some-future-group")
    payload = client._convert_request(request)
    assert payload.model == "alphablue:some-future-group"


def test_alphablue_convert_request_max_tokens(alphablue_env):
    """max_tokens is set from params; max_completion_tokens stays None (AC6)."""
    client = AlphablueClient()
    request = make_alphablue_request(max_tokens=64)
    payload = client._convert_request(request)
    assert payload.max_tokens == 64
    assert payload.max_completion_tokens is None


def test_alphablue_convert_request_temp_top_p_passthrough(alphablue_env):
    """temperature and top_p pass through to the payload (AC7)."""
    client = AlphablueClient()
    request = make_alphablue_request(temperature=0.3, top_p=0.9)
    payload = client._convert_request(request)
    assert payload.temperature == 0.3
    assert payload.top_p == 0.9


def test_alphablue_convert_request_tools(alphablue_env):
    """A populated tool_registry yields tools and parallel_tool_calls (AC7)."""
    from typing import Annotated
    from conduit.capabilities.tools.registry import ToolRegistry

    async def get_weather(city: Annotated[str, "The city to look up"]) -> str:
        """Get the current weather for a city."""
        return "sunny"

    # PEP 563 (module-level `from __future__ import annotations`) stores
    # annotations as strings; Tool validation reads raw annotations, so
    # materialize the real Annotated type for this test-local function.
    get_weather.__annotations__ = {"city": Annotated[str, "The city to look up"]}

    registry = ToolRegistry()
    registry.register_function(get_weather)

    client = AlphablueClient()
    request = make_alphablue_request(tool_registry=registry)
    payload = client._convert_request(request)
    assert payload.tools is not None
    assert len(payload.tools) == 1
    assert payload.tools[0]["function"]["name"] == "get_weather"
    assert payload.parallel_tool_calls is True


def test_alphablue_convert_request_no_tools_by_default(alphablue_env):
    """No tool_registry: tools is None and parallel_tool_calls is None."""
    client = AlphablueClient()
    request = make_alphablue_request()
    payload = client._convert_request(request)
    assert payload.tools is None
    assert payload.parallel_tool_calls is None


@pytest.mark.parametrize("output_type", ["image", "audio", "transcription"])
async def test_alphablue_query_rejects_unsupported_output_types(
    alphablue_env, output_type
):
    """image / audio / transcription raise ValueError (AC8)."""
    client = AlphablueClient()
    request = make_alphablue_request(output_type=output_type)
    with pytest.raises(ValueError, match="Unsupported output type"):
        await client.query(request)


def test_alphablue_construction_is_lazy_without_key(alphablue_env):
    """AlphablueClient() constructs with no ALPHABLUE_API_KEY set (AC9)."""
    client = AlphablueClient()
    assert isinstance(client, AlphablueClient)


def test_alphablue_async_client_no_key_succeeds_with_dummy(alphablue_env):
    """
    async_client with no ALPHABLUE_API_KEY succeeds — the LAN endpoint uses a
    dummy key, so there is NO missing-key error (unlike cloud clients, AC9).
    """
    client = AlphablueClient()
    async_client = client.async_client  # must NOT raise
    assert async_client.api_key == "not-needed"


def test_alphablue_async_client_base_url(alphablue_env):
    """base_url points at the LiteLLM proxy (AC10)."""
    client = AlphablueClient()
    async_client = client.async_client
    # str(base_url) carries a trailing slash on this SDK version — strip it.
    assert str(async_client.base_url).rstrip("/") == "http://172.16.0.2:8086/v1"


def test_alphablue_api_key_env_override(alphablue_env, monkeypatch):
    """A set ALPHABLUE_API_KEY is used (enables a future LiteLLM key, AC11)."""
    monkeypatch.setenv("ALPHABLUE_API_KEY", "xyz")
    client = AlphablueClient()
    assert client.async_client.api_key == "xyz"


def test_alphablue_discover_models_raises(alphablue_env):
    """discover_models raises NotImplementedError (single pinned group, AC12)."""
    client = AlphablueClient()
    with pytest.raises(NotImplementedError):
        client.discover_models()


@pytest.mark.asyncio
async def test_alphablue_mock_text_path(alphablue_env):
    """
    Text path over an in-memory transport: the wire body carries the wire ID
    'alphablue' and max_tokens (not max_completion_tokens); the dummy auth
    header rides along; the response parses into a GenerationResponse.
    """
    fixture = load_alphablue_fixture("alphablue_text.json")
    client, captured = make_alphablue_mock_client(fixture)
    request = make_alphablue_request(max_tokens=64)
    result = await client.query(request)

    assert isinstance(result, GenerationResponse)
    assert result.message.content == "alphablue-ok"
    assert result.metadata.model_slug == "alphablue"
    assert result.metadata.input_tokens == 10
    assert result.metadata.output_tokens == 5
    assert result.metadata.stop_reason == StopReason.STOP

    body = json.loads(captured["request"].content)
    assert str(captured["request"].url) == (
        "http://172.16.0.2:8086/v1/chat/completions"
    )
    assert body["model"] == "alphablue"
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert captured["request"].headers["Authorization"] == "Bearer not-needed"


def test_alphablue_models_json_block():
    """models.json has an alphablue block with the conduit name (AC14)."""
    models = ModelStore.models()
    assert models["alphablue"] == ["alphablue:alphablue"]


def test_alphablue_identify_provider():
    """alphablue:alphablue identifies as the alphablue provider (AC3)."""
    assert ModelStore.identify_provider("alphablue:alphablue") == "alphablue"


# Snapshot of the real (unpatched) validate_model classmethod, taken at
# import time — the autouse mock_model_store_validation fixture replaces the
# class attribute with a MagicMock for the duration of each test.
_AB_REAL_VALIDATE_MODEL = ModelStore.__dict__["validate_model"].__func__


def test_alphablue_validate_model():
    """
    Real (unmocked) validate_model accepts the alphablue name (AC4).
    The autouse conftest fixture mocks ModelStore.validate_model to pass
    through, so call the real classmethod implementation directly.
    """
    assert _AB_REAL_VALIDATE_MODEL(ModelStore, "alphablue:alphablue") == (
        "alphablue:alphablue"
    )


def test_alphablue_modelstore_get_client():
    """get_client dispatches the alphablue name to AlphablueClient (AC2)."""
    client = ModelStore.get_client("alphablue:alphablue", "sdk")
    assert isinstance(client, AlphablueClient)


def test_alphablue_in_list_providers():
    """alphablue is a registered provider (models -p gate; AC16 pre-req, AC15)."""
    assert "alphablue" in ModelStore.list_providers()


@pytest.mark.skipif(
    not ALPHABLUE_LIVE_REACHABLE, reason="alphablue LiteLLM proxy unreachable"
)
@pytest.mark.asyncio
async def test_alphablue_live_text():
    """
    LIVE (1 call, free): text query via the LiteLLM proxy returns non-empty
    content (AC1, client-level). A local thinking model may not follow the
    sentinel formatting, so we assert NON-EMPTY content (not the exact
    string) and use the CLI default max_tokens=2048 for budget. A
    reachable-but-500 endpoint FAILS here deliberately (known LiteLLM issue).
    """
    client = ModelStore.get_client("alphablue:alphablue", "sdk")
    assert isinstance(client, AlphablueClient)
    request = make_alphablue_request(
        messages=[UserMessage(content="Reply with exactly: alphablue-ok")],
        max_tokens=2048,
    )
    result = await client.query(request)
    assert isinstance(result, GenerationResponse)
    assert isinstance(result.message.content, str)
    assert result.message.content.strip() != ""
    assert result.metadata.model_slug == "alphablue"


@pytest.mark.skipif(
    not ALPHABLUE_LIVE_REACHABLE, reason="alphablue LiteLLM proxy unreachable"
)
@pytest.mark.asyncio
async def test_alphablue_live_structured():
    """
    LIVE (1 call, free): structured query returns a parsed Frog (AC13). The
    parsed object comes from the tool_call (instructor TOOLS mode), so it is
    robust to an empty `content` field. max_tokens=2048 for budget.
    """
    client = AlphablueClient()
    request = make_alphablue_request(
        messages=[UserMessage(content="Create a frog to delight me.")],
        response_model=Frog,
        output_type="structured_response",
        max_tokens=2048,
    )
    result = await client.query(request)
    assert isinstance(result.message.parsed, Frog)
    assert isinstance(result.message.parsed.name, str)
