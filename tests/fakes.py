"""Test doubles for the ports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from reescale_free.domain.models import CommandResult


class FakeRunner:
    """Returns canned results keyed by the exact argument tuple; records every call."""

    def __init__(self, responses: Mapping[tuple[str, ...], CommandResult]) -> None:
        self.responses = dict(responses)
        self.calls: list[tuple[str, ...]] = []

    def run(self, args: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        key = tuple(args)
        self.calls.append(key)
        return self.responses.get(key, CommandResult(key, 127, "", "no canned response"))


class FakeLocator:
    """Maps tool names to paths; anything else is 'not found'."""

    def __init__(self, tools: Mapping[str, str]) -> None:
        self.tools = dict(tools)

    def which(self, name: str) -> str | None:
        return self.tools.get(name)


def ok(args: Sequence[str], stdout: str = "") -> CommandResult:
    return CommandResult(tuple(args), 0, stdout, "")


# Trimmed but structurally faithful copies of real FFmpeg 6.1 output.
VERSION_OUT = "ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers\n"
PROBE_VERSION_OUT = "ffprobe version 6.1.1-3ubuntu5 Copyright (c) 2007-2023 the FFmpeg developers\n"

ENCODERS_OUT = """Encoders:
 V..... = Video
 A..... = Audio
 ------
 V....D libx264              libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 (codec h264)
 V....D libx265              libx265 H.265 / HEVC (codec hevc)
 A....D aac                  AAC (Advanced Audio Coding)
"""

FILTERS_OUT = """Filters:
  T.. = Timeline support
  .S. = Slice threading
  ..C = Command support
  A = Audio input/output
  V = Video input/output
  N = Dynamic number and/or type of input/output
  | = Source or sink filter
 ... abench            A->A       Benchmark part of a filtergraph.
 ..C acompressor       A->A       Audio compressor.
 TS. bwdif            V->V       Deinterlace the input image.
 ... decimate          N->V       Decimate frames (post field matching filter).
 ... fieldmatch        N->V       Field matching for inverse telecine.
 TSC hqdn3d            V->V       Apply a High Quality 3D Denoiser.
 ... idet              V->V       Interlace detect Filter.
 ..C scale             V->V       Scale the input video size and/or convert the image format.
 TS. yadif             V->V       Deinterlace the input image.
"""


# FFmpeg 8 prints a 2-character flags column in `-filters` (captured from a CI runner).
FILTERS_OUT_V8 = """Filters:
  T.. = Timeline support
  .S. = Slice threading
  A = Audio input/output
  V = Video input/output
  N = Dynamic number and/or type of input/output
  | = Source or sink filter
 TS aap               AA->A      Apply Affine Projection algorithm to first audio stream.
 .. abench            A->A       Benchmark part of a filtergraph.
 TS bwdif             V->V       Deinterlace the input image.
 .. decimate          N->V       Decimate frames (post field matching filter).
 .. fieldmatch        N->V       Field matching for inverse telecine.
 TS hqdn3d            V->V       Apply a High Quality 3D Denoiser.
 .. idet              V->V       Interlace detect Filter.
 .. scale             V->V       Scale the input video size and/or convert the image format.
 TS yadif             V->V       Deinterlace the input image.
"""


def healthy_environment(
    realesrgan: str | None = "/opt/rs/realesrgan-ncnn-vulkan",
    encoders: str = ENCODERS_OUT,
    filters: str = FILTERS_OUT,
) -> tuple[FakeRunner, FakeLocator]:
    """A fake machine where everything is installed (individual parts can be overridden)."""
    tools = {"ffmpeg": "/usr/bin/ffmpeg", "ffprobe": "/usr/bin/ffprobe"}
    if realesrgan is not None:
        tools["realesrgan-ncnn-vulkan"] = realesrgan
    ffmpeg = "/usr/bin/ffmpeg"
    responses = {
        (ffmpeg, "-version"): ok([ffmpeg, "-version"], VERSION_OUT),
        (ffmpeg, "-hide_banner", "-encoders"): ok([ffmpeg, "-hide_banner", "-encoders"], encoders),
        (ffmpeg, "-hide_banner", "-filters"): ok([ffmpeg, "-hide_banner", "-filters"], filters),
        ("/usr/bin/ffprobe", "-version"): ok(["/usr/bin/ffprobe", "-version"], PROBE_VERSION_OUT),
    }
    return FakeRunner(responses), FakeLocator(tools)
