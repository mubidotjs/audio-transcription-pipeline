import wave
from io import BytesIO
from types import SimpleNamespace

import av
import numpy as np

from app.config import SAMPLE_RATE


def wav_bytes(samples=1600, *, rate=SAMPLE_RATE, channels=1, amplitude=1500):
    output = BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(amplitude.to_bytes(2, "little", signed=True) * samples * channels)
    return output.getvalue()


def encoded_audio(container_format, codec):
    output = BytesIO()
    with av.open(output, mode="w", format=container_format) as container:
        stream = container.add_stream(codec, rate=SAMPLE_RATE)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(
            np.full((1, 4800), 2000, dtype=np.int16), format="s16", layout="mono"
        )
        frame.sample_rate = SAMPLE_RATE
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return output.getvalue()


class FakeWhisper:
    def __init__(self):
        self.calls = []
        self.completed = 0

    def transcribe(self, samples, **kwargs):
        self.calls.append((samples, kwargs))

        def segments():
            yield SimpleNamespace(start=0.01, end=0.04, text=" First.")
            yield SimpleNamespace(start=0.04, end=0.11, text=" Second. ")
            self.completed += 1

        return segments(), SimpleNamespace(language="en", language_probability=0.95)
