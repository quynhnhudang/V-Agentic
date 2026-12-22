"""
voice.py
--------
Edge Voice Microservice for FieldOps-Agentic Engine.

Runs on the technician's edge device (e.g. ruggedized handheld / helmet
unit). Continuously listens for a wake phrase using openWakeWord, then on
detection records a short audio clip, transcribes it locally with a
lightweight Whisper model, and POSTs the resulting text to the FastAPI
gateway's /api/v1/dispatch endpoint.

Run directly:
    python -m src.voice
"""

from __future__ import annotations

import logging
import wave
from array import array
from pathlib import Path

import numpy as np
import requests

from src.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Audio stream parameters
SAMPLE_RATE = 16_000
CHANNELS = 1
CHUNK_SIZE = 1280           # openWakeWord expects 80ms frames @ 16kHz
RECORD_SECONDS = 5
WAKE_WORD_THRESHOLD = 0.5
TEMP_AUDIO_PATH = Path("/tmp/fieldops_capture.wav")


class WakeWordListener:
    """
    Wraps pyaudio + openwakeword to provide a blocking `listen_forever()`
    loop. Import of pyaudio/openwakeword is deferred into __init__ so that
    this module can still be imported (e.g. for testing helpers) on
    machines without audio hardware or the native pyaudio dependency.
    """

    def __init__(self, wake_word_model: str | None = None) -> None:
        try:
            import pyaudio  # noqa: F401
            from openwakeword.model import Model as OWWModel
            from openwakeword.utils import download_models
        except ImportError as exc:
            raise RuntimeError(
                "pyaudio and openwakeword must be installed to run the "
                "voice edge service. Install via requirements-voice.txt."
            ) from exc

        self._pyaudio_module = __import__("pyaudio")
        self._model_name = wake_word_model or settings.wake_word_model

        # openWakeWord's pip wheel ships no model files. download_models()
        # fetches the shared feature models plus the named pretrained model
        # (a no-op for files already on disk). For a custom model path no
        # pretrained name matches, so only the feature models are fetched.
        try:
            download_models([self._model_name])
        except Exception as exc:
            raise RuntimeError(
                f"Could not download openWakeWord models for '{self._model_name}'. "
                "Check network access, or pre-download them once with "
                "`python -c \"from openwakeword.utils import download_models; "
                "download_models()\"`."
            ) from exc

        # ONNX runs everywhere (onnxruntime is a hard dependency of
        # openwakeword); tflite-runtime is only installable on Linux.
        self._oww = OWWModel(wakeword_models=[self._model_name], inference_framework="onnx")
        # Prediction keys are the model name for pretrained models but the
        # file stem for custom model paths, so read the key the model uses.
        self._score_key = next(iter(self._oww.models))
        self._audio_interface = self._pyaudio_module.PyAudio()
        self._stream = None
        self._whisper_model = None  # lazy-loaded

    def _open_stream(self):
        return self._audio_interface.open(
            rate=SAMPLE_RATE,
            channels=CHANNELS,
            format=self._pyaudio_module.paInt16,
            input=True,
            frames_per_buffer=CHUNK_SIZE,
        )

    def _load_whisper(self):
        if self._whisper_model is None:
            import whisper  # deferred import: heavy dependency

            logger.info("Loading local Whisper model (%s)...", settings.whisper_model_size)
            self._whisper_model = whisper.load_model(settings.whisper_model_size)
        return self._whisper_model

    def _record_clip(self, stream, seconds: int = RECORD_SECONDS) -> Path:
        """Record `seconds` of audio from an open stream to a WAV file."""
        n_chunks = int(SAMPLE_RATE / CHUNK_SIZE * seconds)
        frames = array("h")
        for _ in range(n_chunks):
            data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
            frames.frombytes(data)

        with wave.open(str(TEMP_AUDIO_PATH), "wb") as wav_file:
            wav_file.setnchannels(CHANNELS)
            wav_file.setsampwidth(self._audio_interface.get_sample_size(self._pyaudio_module.paInt16))
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(frames.tobytes())

        return TEMP_AUDIO_PATH

    def _transcribe(self, wav_path: Path) -> str:
        model = self._load_whisper()
        result = model.transcribe(str(wav_path), fp16=False)
        text = result.get("text", "").strip()
        logger.info("Transcription: %s", text)
        return text

    @staticmethod
    def _dispatch_to_gateway(query_text: str) -> None:
        """POST the transcribed query to the FastAPI /api/v1/dispatch endpoint."""
        try:
            response = requests.post(
                settings.gateway_dispatch_url,
                json={"query_text": query_text},
                timeout=15,
            )
            response.raise_for_status()
            logger.info("Dispatch response: %s", response.json())
        except requests.RequestException:
            logger.exception("Failed to dispatch transcribed query to gateway.")

    def listen_forever(self) -> None:
        """
        Main loop: continuously feed 80ms audio frames to openWakeWord.
        On wake-word detection, record 5s of follow-up audio, transcribe,
        and dispatch to the backend, then resume listening.
        """
        stream = self._open_stream()
        logger.info("Listening for wake word '%s'...", self._model_name)
        try:
            while True:
                audio_chunk = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                audio_np = np.frombuffer(audio_chunk, dtype=np.int16)
                prediction = self._oww.predict(audio_np)

                score = prediction.get(self._score_key, 0.0)
                if score > WAKE_WORD_THRESHOLD:
                    logger.info("Wake word detected (score=%.2f). Recording query...", score)
                    wav_path = self._record_clip(stream)
                    query_text = self._transcribe(wav_path)
                    if query_text:
                        self._dispatch_to_gateway(query_text)
                    else:
                        logger.info("Empty transcription; ignoring.")
        except KeyboardInterrupt:
            logger.info("Voice service interrupted by user; shutting down.")
        finally:
            stream.stop_stream()
            stream.close()
            self._audio_interface.terminate()


def main() -> None:
    listener = WakeWordListener()
    listener.listen_forever()


if __name__ == "__main__":
    main()
