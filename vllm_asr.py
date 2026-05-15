# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Command-line real-time speech transcription using the vLLM Realtime API.

Start the vLLM server first:

    vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 --enforce-eager

Microphone mode (stream from mic, Ctrl+C to stop):

    python vllm_asr.py --host localhost --port 8000 --mic

File mode (transcribe a WAV file):

    python vllm_asr.py --host localhost --port 8000 --file audio.wav

Requirements: websockets, numpy, pyaudio, soundfile, pybase64
"""

import argparse
import asyncio
import json
import queue
import sys
import threading

import numpy as np
import pybase64 as base64
import websockets

from utils import logger

SAMPLE_RATE = 16_000
CHUNK_MS = 60  # Audio chunk size in milliseconds
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_MS / 1000)

# Shared state between audio producer and WebSocket coroutine
audio_queue: queue.Queue = queue.Queue()
transcription_buffer: list[str] = []
stop_event = threading.Event()


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Simple linear resampling."""
    num_samples = int(len(audio) * target_sr / orig_sr)
    return np.interp(
        np.linspace(0, len(audio) - 1, num_samples),
        np.arange(len(audio)),
        audio,
    ).astype(np.float32)


def encode_chunk(pcm16: np.ndarray) -> str:
    """Base64-encode a PCM16 numpy array."""
    return base64.b64encode(pcm16.tobytes()).decode("utf-8")


async def websocket_session(ws_url: str, model: str, api_key: str | None = None):
    """Connect to WebSocket, stream audio and receive transcription."""
    extra_headers = {}
    if api_key:
        extra_headers["Authorization"] = f"Bearer {api_key}"
    async with websockets.connect(ws_url, additional_headers=extra_headers) as ws:
        # Wait for session.created
        await ws.recv()

        # Send session update with model
        await ws.send(json.dumps({"type": "session.update", "model": model}))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        async def send_audio():
            while not stop_event.is_set():
                try:
                    chunk = await asyncio.to_thread(audio_queue.get, timeout=0.1)
                    await ws.send(
                        json.dumps(
                            {"type": "input_audio_buffer.append", "audio": chunk}
                        )
                    )
                except queue.Empty:
                    continue

            # Send final commit and flush
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            # Give the server a moment to finalize
            await asyncio.sleep(0.5)

        async def receive_transcription():
            async for message in ws:
                data = json.loads(message)
                if data.get("type") == "transcription.delta":
                    text = data["delta"]
                    transcription_buffer.append(text)
                    sys.stdout.write(text)
                    sys.stdout.flush()
                elif data.get("type") == "transcription.done":
                    print()  # newline after final transcription

        await asyncio.gather(send_audio(), receive_transcription())


def start_ws_thread(ws_url: str, model: str, api_key: str | None = None):
    """Run the WebSocket session in a background thread."""
    try:
        asyncio.run(websocket_session(ws_url, model, api_key))
    except Exception as e:
        if not stop_event.is_set():
            logger.error(f"WebSocket error: {e}")


def run_mic(
    ws_url: str, model: str, device: int | None = None, api_key: str | None = None
):
    """Capture from microphone and stream to server."""
    try:
        import pyaudio
    except ImportError:
        logger.error("pyaudio is required for mic mode. Install: pip install pyaudio")
        sys.exit(1)

    p = pyaudio.PyAudio()

    # Try common sample rates; many Linux mic devices don't support 16kHz
    candidate_rates = [SAMPLE_RATE, 44100, 48000, 22050, 8000]
    mic_rate = None
    for rate in candidate_rates:
        try:
            if device is not None:
                dev_info = p.get_device_info_by_index(device)
                if int(dev_info["maxInputChannels"]) <= 0:
                    continue
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=rate,
                input=True,
                input_device_index=device,
                frames_per_buffer=int(rate * CHUNK_MS / 1000),
                start=False,
            )
            stream.close()
            mic_rate = rate
            break
        except OSError:
            continue

    if mic_rate is None:
        p.terminate()
        logger.error("No supported sample rate found for the selected microphone.")
        sys.exit(1)

    if mic_rate != SAMPLE_RATE:
        logger.info(f"Mic uses {mic_rate}Hz, resampling to {SAMPLE_RATE}Hz.")

    chunk_frames = int(mic_rate * CHUNK_MS / 1000)
    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=mic_rate,
        input=True,
        input_device_index=device,
        frames_per_buffer=chunk_frames,
    )

    # Start WebSocket thread
    ws_thread = threading.Thread(
        target=start_ws_thread, args=(ws_url, model, api_key), daemon=True
    )
    ws_thread.start()

    logger.info("Recording... Press Ctrl+C to stop.")
    try:
        while True:
            data = stream.read(chunk_frames, exception_on_overflow=False)
            pcm16 = np.frombuffer(data, dtype=np.int16)

            # Resample to 16kHz if needed
            if mic_rate != SAMPLE_RATE:
                audio_float = pcm16.astype(np.float32) / 32767.0
                target_len = int(len(audio_float) * SAMPLE_RATE / mic_rate)
                resampled = np.interp(
                    np.linspace(0, len(audio_float) - 1, target_len),
                    np.arange(len(audio_float)),
                    audio_float,
                )
                pcm16 = (np.clip(resampled, -1.0, 1.0) * 32767).astype(np.int16)

            b64_chunk = encode_chunk(pcm16)
            audio_queue.put(b64_chunk)
    except KeyboardInterrupt:
        logger.info("Stopping...")
    finally:
        stop_event.set()
        stream.stop_stream()
        stream.close()
        p.terminate()
        ws_thread.join(timeout=5)


def run_file(ws_url: str, model: str, filepath: str, api_key: str | None = None):
    """Read a WAV file and stream it to the server."""
    try:
        import soundfile as sf
    except ImportError:
        logger.error(
            "soundfile is required for file mode. Install: pip install soundfile"
        )
        sys.exit(1)

    audio, sr = sf.read(filepath, dtype="float32")

    # Convert to mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Resample to 16kHz if needed
    if sr != SAMPLE_RATE:
        audio = resample_audio(audio, sr, SAMPLE_RATE)

    # Start WebSocket thread
    ws_thread = threading.Thread(
        target=start_ws_thread, args=(ws_url, model, api_key), daemon=True
    )
    ws_thread.start()

    # Enqueue all chunks
    for i in range(0, len(audio), CHUNK_SAMPLES):
        chunk = audio[i : i + CHUNK_SAMPLES]
        # Pad last chunk with zeros if needed
        if len(chunk) < CHUNK_SAMPLES:
            chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
        pcm16 = (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16)
        b64_chunk = encode_chunk(pcm16)
        audio_queue.put(b64_chunk)

    # Signal end of audio
    stop_event.set()
    ws_thread.join(timeout=30)

    logger.info(f"Final: {''.join(transcription_buffer)}")


def main():
    parser = argparse.ArgumentParser(
        description="Real-time speech transcription via vLLM Realtime API (CLI)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-ASR-1.7B",
        help="Model served by the vLLM server.",
    )
    parser.add_argument(
        "--host", type=str, default="localhost", help="vLLM server host."
    )
    parser.add_argument("--port", type=int, default=8000, help="vLLM server port.")
    parser.add_argument(
        "--mic",
        action="store_true",
        help="Capture from microphone (real-time).",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Transcribe a WAV file (any sample rate, mono or stereo).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="PyAudio input device index (use --list-devices to see).",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices and exit.",
    )
    parser.add_argument(
        "--chunk-ms",
        type=int,
        default=CHUNK_MS,
        help=f"Audio chunk size in milliseconds (default: {CHUNK_MS}).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional API key for authentication (sent as Bearer token).",
    )
    args = parser.parse_args()

    global CHUNK_SAMPLES
    CHUNK_SAMPLES = int(SAMPLE_RATE * args.chunk_ms / 1000)

    if args.list_devices:
        try:
            import pyaudio
        except ImportError:
            logger.error("pyaudio required. Install: pip install pyaudio")
            sys.exit(1)
        p = pyaudio.PyAudio()
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if int(info["maxInputChannels"]) > 0:
                print(f"[{i}] {info['name']}")
        p.terminate()
        return

    ws_url = f"ws://{args.host}:{args.port}/v1/realtime"

    if args.file:
        run_file(ws_url, args.model, args.file, api_key=args.api_key)
    elif args.mic:
        run_mic(ws_url, args.model, device=args.device, api_key=args.api_key)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
