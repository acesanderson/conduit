from __future__ import annotations
from pydantic import BaseModel, Field
from enum import Enum


class GoogleTTSVoice(str, Enum):
    """Available voices for Google Gemini TTS (prebuilt voices verified
    against gemini-3.8-flash-tts / gemini-3.8-flash-lite-tts; 'charlie'
    is no longer offered)."""

    AOEDE = "aoede"
    CHARON = "charon"
    FENRIR = "fenrir"
    KORE = "kore"
    PUCK = "puck"


class GoogleTTSModel(str, Enum):
    """Available Google TTS models"""

    GEMINI_3_8_FLASH_TTS = "gemini-3.8-flash-tts"
    GEMINI_3_8_FLASH_LITE_TTS = "gemini-3.8-flash-lite-tts"


class GoogleAudioFormat(str, Enum):
    """Available audio formats.

    Note: the native generateContent TTS path always returns WAV;
    this enum is retained for caller compatibility.
    """

    MP3 = "mp3"
    WAV = "wav"
    OPUS = "opus"
    AAC = "aac"
    FLAC = "flac"
    PCM = "pcm"


class GoogleAudioParams(BaseModel):
    """Parameters for Google audio generation (TTS)"""

    voice: GoogleTTSVoice = Field(
        default=GoogleTTSVoice.AOEDE,
        description="Voice to use for TTS",
    )
    model: GoogleTTSModel = Field(
        default=GoogleTTSModel.GEMINI_3_8_FLASH_TTS,
        description="TTS model to use",
    )
    response_format: GoogleAudioFormat = Field(
        default=GoogleAudioFormat.WAV,
        description="Audio format (native TTS returns WAV regardless)",
    )
