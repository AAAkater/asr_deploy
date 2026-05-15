"""ASR Stream WebSocket Client.

Streams audio to a FunASR server via WebSocket for real-time/offline speech
recognition. Supports microphone, WAV/PCM files, and SCP file lists.

Usage:
    python asr_stream_client.py --host localhost --port 10095 --mode 2pass
    python asr_stream_client.py --audio_in audio.wav --mode offline
    python asr_stream_client.py --audio_in filelist.scp --thread_num 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import ssl
import wave
from multiprocessing import Process
from pathlib import Path
from typing import TextIO

import websockets
from pydantic import BaseModel, Field

from utils import logger

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


class StreamConfig(BaseModel):
    """Configuration for the ASR streaming client."""

    host: str = "localhost"
    port: int = 10095
    chunk_size: list[int] = Field(default_factory=lambda: [5, 10, 5])
    chunk_interval: int = 10
    hotword: str = ""
    audio_in: str | None = None
    audio_fs: int = 16000
    thread_num: int = 1
    words_max_print: int = 10000
    output_dir: str | None = None
    ssl: bool = True
    use_itn: bool = True
    mode: str = "2pass"  # "offline" | "online" | "2pass"

    @property
    def stride(self) -> int:
        """Audio chunk stride in bytes."""
        return int(
            60 * self.chunk_size[1] / self.chunk_interval / 1000 * self.audio_fs * 2
        )

    @property
    def chunk_duration_sec(self) -> float:
        """Duration of one chunk in seconds."""
        return 60 * self.chunk_size[1] / self.chunk_interval / 1000


# ---------------------------------------------------------------------------
# Hotword helpers
# ---------------------------------------------------------------------------


def parse_hotword(hotword_path: str) -> str:
    """Parse a hotword file line-by-line.

    Format: ``<word phrase> <weight>``, one per line (e.g. ``阿里巴巴 20``).
    Returns a JSON string (empty ``"{}"`` if the path is empty or unset).
    """
    if not hotword_path.strip():
        return "{}"

    fst_dict: dict[str, int] = {}
    for lineno, line in enumerate(Path(hotword_path).read_text().splitlines(), start=1):
        words = line.strip().split()
        if len(words) < 2:
            logger.warning(
                f"L{lineno}: invalid hotword line, expected '<word> <weight>': {line.strip()}"
            )
            continue
        try:
            fst_dict[" ".join(words[:-1])] = int(words[-1])
        except ValueError:
            logger.warning(
                f"L{lineno}: non-integer weight in hotword line: {line.strip()}"
            )

    logger.debug(f"Hotwords loaded: {fst_dict}")
    return json.dumps(fst_dict)


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------


def read_audio_file(wav_path: str, default_fs: int) -> tuple[bytes, int, str]:
    """Read an audio file, returning ``(bytes, sample_rate, format)``.

    * ``.pcm`` — raw 16-bit PCM (returns *default_fs*).
    * ``.wav`` — reads Wave header for sample rate and frames.
    * Everything else — returned as raw bytes with format ``"others"``.
    """
    path = Path(wav_path)

    match path.suffix.lower():
        case ".pcm":
            return path.read_bytes(), default_fs, "pcm"
        case ".wav":
            with wave.open(str(path), "rb") as wf:
                return bytes(wf.readframes(wf.getnframes())), wf.getframerate(), "pcm"
        case _:
            return path.read_bytes(), default_fs, "others"


def parse_scp_file(scp_path: str) -> list[tuple[str, str]]:
    """Parse an SCP file.  Each non-empty line becomes ``(name, path)``."""
    result: list[tuple[str, str]] = []
    for line in Path(scp_path).read_text().splitlines():
        if not (line := line.strip()):
            continue
        parts = line.split()
        result.append((parts[0], parts[1]) if len(parts) > 1 else ("demo", parts[0]))
    return result


def ensure_output_dir(output_dir: str | None) -> Path | None:
    """Create output directory if configured; return a Path or None."""
    if output_dir is None:
        return None
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# WebSocket helpers
# ---------------------------------------------------------------------------


def build_ws_uri(cfg: StreamConfig) -> tuple[str, ssl.SSLContext | None]:
    """Return ``(uri, ssl_context)`` for the WebSocket connection."""
    protocol = "wss" if cfg.ssl else "ws"
    uri = f"{protocol}://{cfg.host}:{cfg.port}"
    ssl_ctx: ssl.SSLContext | None = None
    if cfg.ssl:
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE
    return uri, ssl_ctx


def make_init_message(
    cfg: StreamConfig,
    wav_name: str,
    sample_rate: int,
    wav_format: str,
    hotword_msg: str,
) -> str:
    """Build the initial JSON handshake message."""
    return json.dumps(
        {
            "mode": cfg.mode,
            "chunk_size": cfg.chunk_size,
            "chunk_interval": cfg.chunk_interval,
            "audio_fs": sample_rate,
            "wav_name": wav_name,
            "wav_format": wav_format,
            "is_speaking": True,
            "hotwords": hotword_msg,
            "itn": cfg.use_itn,
        }
    )


# ---------------------------------------------------------------------------
# Record coroutines (audio → server)
# ---------------------------------------------------------------------------


async def record_microphone(cfg: StreamConfig, ws: websockets.ClientConnection) -> None:
    """Capture mic audio via PyAudio and stream chunks to the server."""
    import numpy as np
    import pyaudio

    TARGET_RATE = 16000
    chunk_size_ms = 60 * cfg.chunk_size[1] / cfg.chunk_interval

    pa = pyaudio.PyAudio()

    # Probe the device for a supported sample rate
    candidate_rates = [TARGET_RATE, 44100, 48000, 22050, 8000]
    mic_rate = None
    for rate in candidate_rates:
        try:
            test_stream = pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=rate,
                input=True,
                frames_per_buffer=int(rate / 1000 * chunk_size_ms),
                start=False,
            )
            test_stream.close()
            mic_rate = rate
            break
        except OSError:
            continue

    if mic_rate is None:
        pa.terminate()
        raise RuntimeError(
            "No supported sample rate found for the microphone. "
            f"Tried {candidate_rates}"
        )

    if mic_rate != TARGET_RATE:
        print(
            f"Mic uses {mic_rate}Hz, resampling to {TARGET_RATE}Hz.",
            flush=True,
        )

    CHUNK = int(mic_rate / 1000 * chunk_size_ms)
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=mic_rate,
        input=True,
        frames_per_buffer=CHUNK,
    )

    hotword_msg = parse_hotword(cfg.hotword)
    init_msg = make_init_message(cfg, "microphone", TARGET_RATE, "pcm", hotword_msg)
    await ws.send(init_msg)

    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)

            # Resample to 16 kHz if necessary
            if mic_rate != TARGET_RATE:
                pcm16 = np.frombuffer(data, dtype=np.int16)
                audio_float = pcm16.astype(np.float32) / 32767.0
                target_len = int(len(audio_float) * TARGET_RATE / mic_rate)
                resampled = np.interp(
                    np.linspace(0, len(audio_float) - 1, target_len),
                    np.arange(len(audio_float)),
                    audio_float,
                )
                data = (
                    (np.clip(resampled, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
                )

            await ws.send(data)
            await asyncio.sleep(0.005)
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


async def record_from_scp(
    cfg: StreamConfig,
    ws: websockets.ClientConnection,
    chunk_begin: int,
    chunk_size: int,
    offline_done: asyncio.Event,
) -> None:
    """Stream one or more audio files (from SCP list) to the server."""
    if cfg.audio_in and cfg.audio_in.endswith(".scp"):
        entries = parse_scp_file(cfg.audio_in)
    else:
        entries = [("demo", cfg.audio_in or "")]

    hotword_msg = parse_hotword(cfg.hotword)

    if chunk_size > 0:
        entries = entries[chunk_begin : chunk_begin + chunk_size]

    for wav_name, wav_path in entries:
        if not wav_path.strip():
            continue

        audio_bytes, sample_rate, wav_format = read_audio_file(wav_path, cfg.audio_fs)

        stride = int(
            60 * cfg.chunk_size[1] / cfg.chunk_interval / 1000 * sample_rate * 2
        )
        chunk_num = (len(audio_bytes) - 1) // stride + 1

        # Initial handshake
        await ws.send(
            make_init_message(cfg, wav_name, sample_rate, wav_format, hotword_msg)
        )

        # Send audio in chunks
        for i in range(chunk_num):
            beg = i * stride
            await ws.send(audio_bytes[beg : beg + stride])

            if i == chunk_num - 1:
                await ws.send(json.dumps({"is_speaking": False}))

            duration = 0.001 if cfg.mode == "offline" else cfg.chunk_duration_sec
            await asyncio.sleep(duration)

    if cfg.mode != "offline":
        await asyncio.sleep(2)

    # In offline mode, block until the server sends is_final
    if cfg.mode == "offline":
        while not offline_done.is_set():
            await asyncio.sleep(0.5)

    await ws.close()


# ---------------------------------------------------------------------------
# Message handler (server → console / file)
# ---------------------------------------------------------------------------


async def handle_messages(
    client_id: str,
    ws: websockets.ClientConnection,
    cfg: StreamConfig,
    offline_done: asyncio.Event,
) -> None:
    """Consume and display ASR results from the server."""
    text = ""
    text_2pass_online = ""
    text_2pass_offline = ""

    out_dir = ensure_output_dir(cfg.output_dir)
    writer: TextIO | None = (
        (out_dir / f"text.{client_id}").open("a", encoding="utf-8") if out_dir else None
    )

    try:
        async for raw in ws:
            msg: dict = json.loads(raw)
            wav_name: str = msg.get("wav_name", "demo")
            txt: str = msg.get("text", "")
            ts: str = msg.get("timestamp", "")

            if msg.get("is_final", False):
                offline_done.set()

            # Write to file
            if writer is not None:
                writer.write(
                    f"{wav_name}\t{txt}\t{ts}\n" if ts else f"{wav_name}\t{txt}\n"
                )

            if "mode" not in msg:
                continue

            match msg["mode"]:
                case "online":
                    text = (text + txt)[-cfg.words_max_print :]
                    print(f"\rpid{client_id}: {text}", end="")

                case "offline":
                    text += f"{txt} timestamp: {ts}" if ts else txt
                    print(f"\npid{client_id}: {wav_name}: {text}")
                    offline_done.set()

                case "2pass-online":
                    text_2pass_online = (text_2pass_online + txt)[
                        -cfg.words_max_print :
                    ]
                    combined = text_2pass_offline + text_2pass_online
                    print(f"\rpid{client_id}: {combined}", end="")

                case "2pass-offline":
                    text_2pass_online = ""
                    text_2pass_offline = (text_2pass_offline + txt)[
                        -cfg.words_max_print :
                    ]
                    print(f"\rpid{client_id}: {text_2pass_offline}", end="")

                case _:
                    logger.debug(f"pid{client_id}: unknown mode '{msg['mode']}': {txt}")

    except Exception:
        logger.exception(f"pid{client_id}: message handler crashed")
    finally:
        if writer is not None:
            writer.close()


# ---------------------------------------------------------------------------
# Client entry point
# ---------------------------------------------------------------------------


async def ws_client(
    client_id: str, cfg: StreamConfig, chunk_begin: int, chunk_size: int
) -> None:
    """Run a single WebSocket client task."""
    uri, ssl_ctx = build_ws_uri(cfg)
    logger.info(f"Connecting to {uri} ...")

    offline_done = asyncio.Event()

    async with websockets.connect(
        uri,
        subprotocols=["binary"],
        ping_interval=None,
        ssl=ssl_ctx,
    ) as ws:
        sender = (
            record_from_scp(cfg, ws, chunk_begin, chunk_size, offline_done)
            if cfg.audio_in
            else record_microphone(cfg, ws)
        )
        receiver = handle_messages(client_id, ws, cfg, offline_done)
        await asyncio.gather(sender, receiver)


def one_thread(
    client_id: int, cfg: StreamConfig, chunk_begin: int, chunk_size: int
) -> None:
    """Entry point for a child process."""
    asyncio.run(ws_client(str(client_id), cfg, chunk_begin, chunk_size))


# ---------------------------------------------------------------------------
# Worker distribution
# ---------------------------------------------------------------------------


def _distribute(total: int, num_workers: int) -> list[int]:
    """Distribute *total* items across *num_workers* as evenly as possible."""
    base = max(total // num_workers, 1) if total >= num_workers else 1
    remainder = max(0, total - base * num_workers)
    return [base + (1 if i < remainder else 0) for i in range(num_workers)]


# ---------------------------------------------------------------------------
# CLI & main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    p = argparse.ArgumentParser(description="ASR streaming WebSocket client (FunASR)")
    p.add_argument("--host", default="localhost", help="Server hostname")
    p.add_argument("--port", type=int, default=10095, help="Server port")
    p.add_argument(
        "--chunk_size", default="5, 10, 5", help="Comma-separated chunk sizes"
    )
    p.add_argument("--chunk_interval", type=int, default=10, help="Chunk interval (ms)")
    p.add_argument("--hotword", default="", help="Hotword file path")
    p.add_argument("--audio_in", default=None, help="Audio file (.wav, .pcm, .scp)")
    p.add_argument("--audio_fs", type=int, default=16000, help="Sample rate")
    p.add_argument(
        "--thread_num", type=int, default=1, help="Number of parallel processes"
    )
    p.add_argument(
        "--words_max_print", type=int, default=10000, help="Max display chars"
    )
    p.add_argument("--output_dir", default=None, help="Directory for result files")
    p.add_argument(
        "--ssl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable wss://",
    )
    p.add_argument(
        "--itn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable inverse text normalization",
    )
    p.add_argument(
        "--mode",
        default="2pass",
        choices=["offline", "online", "2pass"],
        help="Recognition mode",
    )
    return p


def main() -> None:
    """Parse args, spawn worker processes, wait for completion."""
    args = build_parser().parse_args()

    cfg = StreamConfig(
        host=args.host,
        port=args.port,
        chunk_size=[int(x) for x in args.chunk_size.split(",")],
        chunk_interval=args.chunk_interval,
        hotword=args.hotword,
        audio_in=args.audio_in,
        audio_fs=args.audio_fs,
        thread_num=args.thread_num,
        words_max_print=args.words_max_print,
        output_dir=args.output_dir,
        ssl=args.ssl,
        use_itn=args.itn,
        mode=args.mode,
    )

    logger.info(f"Config: {cfg}")

    # Microphone mode → single process
    if cfg.audio_in is None:
        p = Process(target=one_thread, args=(0, cfg, 0, 0))
        p.start()
        p.join()
        logger.info("Done.")
        return

    # File / SCP mode → possibly multi-process
    entries = (
        parse_scp_file(cfg.audio_in)
        if cfg.audio_in.endswith(".scp")
        else [("demo", cfg.audio_in)]
    )
    chunk_sizes = _distribute(len(entries), cfg.thread_num)

    processes: list[Process] = []
    offset = 0
    for i, size in enumerate(chunk_sizes):
        p = Process(target=one_thread, args=(i, cfg, offset, size))
        offset += size
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    logger.info(f"Done. Processed {len(entries)} entries.")


if __name__ == "__main__":
    main()
