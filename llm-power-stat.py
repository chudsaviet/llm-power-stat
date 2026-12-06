import argparse
import asyncio
import contextlib
import csv
import random
import re
import signal
import subprocess
import sys
import textwrap
import time
from collections import Counter
from collections.abc import Iterator
from datetime import datetime
from typing import NamedTuple, Self

import httpx

SMI_EXECUTABLE: str = "/usr/bin/nvidia-smi"
POWER_SAMPLING_INTERVAL_SEC: float = 1.0
# Read on every sample, in this order. Values come back with units, e.g. "150.23 W",
# "225 MHz" and "P8"; parse_number() and parse_pstate() strip them.
SAMPLE_COLUMNS: list[str] = [
    "power.draw",
    "clocks.current.graphics",
    "clocks.current.sm",
    "clocks.current.memory",
    "clocks.current.video",
    "pstate",
]
# Shelly Gen2+ RPC (Gen2, Gen3, Gen4 plugs and switches): status of the first relay.
# "apower" is the active power in watts, measured at the wall for everything behind the outlet.
SHELLY_STATUS_PATH: str = "/rpc/Switch.GetStatus?id=0"
# apower is a ~1 s average, refreshed about once a second, so a reading taken at time t
# can describe any time back to t - 2 s (measured on a Plug US Gen4 with CPU load steps).
# Readings taken less than this long after a prompt started may include the idle time before it.
SHELLY_LOOKBACK_SEC: float = 2.0
# The Shelly normally answers in < 0.1 s. A short timeout keeps a lost packet from
# stalling the sampling tick, which also waits for the GPU readings.
SHELLY_TIMEOUT_SEC: float = 2.0


# Diagnostics go to STDERR so STDOUT carries only CSV data.
# Write errors are ignored: after an SSH hangup the terminal is gone, and a failed
# log line must not abort the run or, worse, the power limit restore on exit.
def log(*args, **kwargs) -> None:
    try:
        print(*args, file=sys.stderr, **kwargs)
    except OSError:
        pass


# SIGTERM (kill, systemd stop) and SIGHUP (closed terminal / SSH session) would
# otherwise end the process without running __exit__, leaving GPUs power-limited.
# Raising SystemExit unwinds the stack normally, so the limits get restored.
def raise_system_exit(signum: int, frame) -> None:
    raise SystemExit(128 + signum)


# Accepts "host:port", "http(s)://host:port" and the OpenAI-style ".../v1" base URL.
# Requests add "/v1/..." themselves, so a trailing "/v1" is dropped.
def to_base_url(api_endpoint: str) -> str:
    url: str = api_endpoint if "://" in api_endpoint else f"http://{api_endpoint}"
    url = url.rstrip("/")
    return url.removesuffix("/v1")


class GPU(NamedTuple):
    """Installed system GPU description."""

    model_name: str
    uuid: str
    # The script never goes to power_max_limit in order to keep safe operation.
    power_default_limit: int
    power_min_limit: int


class GPUSample(NamedTuple):
    """One nvidia-smi reading of a GPU, taken while a prompt runs."""

    power_W: float
    clock_graphics_MHz: float
    clock_sm_MHz: float
    clock_memory_MHz: float
    clock_video_MHz: float
    pstate: int


class GPUSummary(NamedTuple):
    """One GPU's values in a CSV row: averages over the prompt, and the most common P-state."""

    power_W: int
    clock_graphics_MHz: int
    clock_sm_MHz: int
    clock_memory_MHz: int
    clock_video_MHz: int
    pstate: int


# "150.23 W" -> 150.23. The unit must be there, so a changed nvidia-smi format fails loudly.
def parse_number(text: str, unit: str) -> float:
    return float(text.removesuffix(unit).strip())


# "P8" -> 8
def parse_pstate(text: str) -> int:
    return int(text.removeprefix("P"))


def mean_int(readings: list[GPUSample], field: str) -> int:
    return int(sum(getattr(r, field) for r in readings) / len(readings))


# Matches lines like: "GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-1234abcd-...)"
GPU_LINE_RE = re.compile(
    r"^GPU\s+(?P<index>\d+):\s+(?P<model_name>.+?)\s+\(UUID:\s*(?P<uuid>[^)\s]+)\s*\)\s*$"
)


class LLMPowerStat:
    """Measures GPU power settings vs LLM inference performance."""

    def __init__(
        self,
        api_endpoint: str,
        api_key_file: str | None,
        nvidia_smi_executable: str,
        power_step_W: int,
        prompt: str,
        tokens_limit: int,
        warmup_minutes: int,
        sweeps: int,
        dry_run: bool,
        shelly_address: str | None = None,
    ) -> None:
        self.api_endpoint: str = api_endpoint
        self.api_key_file: str | None = api_key_file
        self.nvidia_smi_executable: str = nvidia_smi_executable
        self.power_step_W: int = power_step_W
        self.prompt: str = prompt
        self.tokens_limit: int = tokens_limit
        self.warmup_minutes: int = warmup_minutes
        self.sweeps: int = sweeps
        self.dry_run = dry_run
        self.shelly_address: str | None = shelly_address
        # One seed for the whole run, so every measured prompt generates the same text.
        self.seed: int = random.randrange(2**31)
        log(f"Using seed {self.seed} for all measured prompts.")

        log("Listing local GPUs...")
        self.gpus: list[GPU] = self.list_gpus()
        # Limits in effect before the script changed anything; __exit__ restores them.
        self.original_power_limits: list[float] = [
            float(self.query_gpu(gpu.uuid, ["power.limit"])[0].rstrip("W").strip())
            for gpu in self.gpus
        ]

        self.api_key: str | None = None
        if self.api_key_file is not None:
            with open(self.api_key_file) as f:
                # Strip the trailing newline: h11 rejects header values containing "\n".
                self.api_key = f.read().strip()
            # Fail early with our own message: h11's header error would print the key.
            if not (self.api_key.isascii() and self.api_key.isprintable()):
                raise ValueError(
                    f"API key in {self.api_key_file} contains non-printable or non-ASCII characters."
                )

        headers: dict[str, str] = {}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        # One event loop for the object's lifetime: the AsyncClient's connection pool
        # is bound to the loop it first runs on, so asyncio.run() per call would break it.
        self.runner: asyncio.Runner = asyncio.Runner()
        self.http_client: httpx.AsyncClient = httpx.AsyncClient(
            base_url=to_base_url(self.api_endpoint),
            headers=headers,
            timeout=httpx.Timeout(10.0, read=None),
        )
        # A separate client, so the llama.cpp API key is never sent to the Shelly.
        self.shelly_client: httpx.AsyncClient | None = None
        if self.shelly_address is not None:
            self.shelly_client = httpx.AsyncClient(
                base_url=to_base_url(self.shelly_address),
                timeout=httpx.Timeout(SHELLY_TIMEOUT_SEC),
            )
            # Read once now, so a wrong address fails before the warmup, not after it.
            # Reading changes nothing on the device, so this happens in dry run too.
            try:
                power: float = self.runner.run(self._read_system_power_async())
            except BaseException:
                self._close_clients()
                raise
            log(f"Shelly at {to_base_url(self.shelly_address)} reads {power}W system power.")

    def __enter__(self) -> Self:
        return self

    # Runs on normal exit, on exceptions, on Ctrl+C (KeyboardInterrupt) and on SIGTERM/SIGHUP.
    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            self.restore_power()
        finally:
            self._close_clients()

    def _close_clients(self) -> None:
        try:
            self.runner.run(self.http_client.aclose())
            if self.shelly_client is not None:
                self.runner.run(self.shelly_client.aclose())
        finally:
            self.runner.close()

    # Will throw exception if anything wrong.
    # Returns the stdout. Ignores the stderr.
    def run_smi(self, parameters: list[str]) -> str:
        return subprocess.run(
            [self.nvidia_smi_executable] + parameters,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout

    def query_gpu(self, uuid: str, columns: list[str]) -> list[str]:
        text = self.run_smi(["-i", uuid, "--query-gpu", ",".join(columns)])
        return [x.strip() for x in text.split("\n")[1].split(",")]

    # Returns GPUs sorted by nvidia-smi GPU index (GPU 0, GPU 1, ...).
    # The index itself is not stored in GPU; list position is the only record of it.
    def list_gpus(self) -> list[GPU]:
        text = self.run_smi(["--list-gpus"])
        indexed: list[tuple[int, str, str]] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            match = GPU_LINE_RE.match(line)
            if match is None:
                raise ValueError(f"Unexpected nvidia-smi --list-gpus line: {line!r}")
            indexed.append((int(match["index"]), match["model_name"], match["uuid"]))
        indexed.sort(key=lambda item: item[0])

        gpus: list[GPU] = []
        for _, model_name, uuid in indexed:
            gpu_parameters = self.query_gpu(
                uuid,
                [
                    "power.default_limit",
                    "power.min_limit",
                ],
            )
            gpus.append(
                GPU(
                    model_name=model_name,
                    uuid=uuid,
                    power_default_limit=int(
                        float(gpu_parameters[0].rstrip("W").strip())
                    ),
                    power_min_limit=int(float(gpu_parameters[1].rstrip("W").strip())),
                )
            )

        return gpus

    # Prints GPUs in list order, numbered the same way nvidia-smi does: "GPU 0: ...".
    def print_gpus(self) -> None:
        for index, gpu in enumerate(self.gpus):
            log(f"GPU {index}: {gpu.model_name} (UUID: {gpu.uuid})")
            log(f"  Power default limit: {gpu.power_default_limit}W")
            log(f"  Power min limit: {gpu.power_min_limit}W")

    # One nvidia-smi call per GPU reads every SAMPLE_COLUMNS value. Returned in list order.
    def get_current_state(self) -> list[GPUSample]:
        result: list[GPUSample] = []
        for gpu in self.gpus:
            values: list[str] = self.query_gpu(gpu.uuid, SAMPLE_COLUMNS)
            result.append(
                GPUSample(
                    power_W=parse_number(values[0], "W"),
                    clock_graphics_MHz=parse_number(values[1], "MHz"),
                    clock_sm_MHz=parse_number(values[2], "MHz"),
                    clock_memory_MHz=parse_number(values[3], "MHz"),
                    clock_video_MHz=parse_number(values[4], "MHz"),
                    pstate=parse_pstate(values[5]),
                )
            )
        return result

    # Whole-system power in watts from the Shelly outlet.
    async def _read_system_power_async(self) -> float:
        assert self.shelly_client is not None
        try:
            response: httpx.Response = await self.shelly_client.get(SHELLY_STATUS_PATH)
        except httpx.HTTPError as e:
            raise RuntimeError(f"Cannot read the Shelly at {self.shelly_address}: {e!r}") from None
        if response.status_code != 200:
            raise RuntimeError(
                f"Shelly at {self.shelly_address} returned {response.status_code}: {response.text[:500]}"
            )
        try:
            return float(response.json()["apower"])
        except (ValueError, KeyError, TypeError):
            raise RuntimeError(
                f"Shelly at {self.shelly_address} sent no apower in {SHELLY_STATUS_PATH}; "
                "is it a Gen2+ Shelly with power metering?"
            ) from None

    # For use during a prompt: returns (time.monotonic() of the reading, watts), or None if
    # the read failed. The Shelly is on Wi-Fi, so a lost packet is logged and skipped
    # instead of ending a sweep that may have run for hours.
    async def _try_read_system_power(self) -> tuple[float, float] | None:
        try:
            power: float = await self._read_system_power_async()
        except RuntimeError as e:
            log(f" [Skipped a Shelly reading: {e}]", end="", flush=True)
            return None
        return time.monotonic(), power

    # One sampling tick: every GPU, plus a timed Shelly reading if a Shelly is set (else None).
    # Both are read at the same time, so the tick takes as long as the slower one.
    async def _take_sample(self) -> tuple[list[GPUSample], tuple[float, float] | None]:
        # nvidia-smi blocks, so run it in a thread to keep the POST progressing.
        gpu_reading = asyncio.to_thread(self.get_current_state)
        if self.shelly_client is None:
            return await gpu_reading, None
        gpu_samples, system_reading = await asyncio.gather(
            gpu_reading, self._try_read_system_power()
        )
        return gpu_samples, system_reading

    # Average system power over a prompt that started at start (time.monotonic()), from the
    # (time, watts) readings taken while it ran. Only readings taken SHELLY_LOOKBACK_SEC or more
    # after the start are used: they describe time fully inside the prompt. Every reading is
    # taken before the reply arrives, so none describes time after the prompt.
    async def _system_power_during(
        self, start: float, readings: list[tuple[float, float]]
    ) -> int:
        kept: list[float] = [
            power for t, power in readings if t >= start + SHELLY_LOOKBACK_SEC
        ]
        # A prompt shorter than ~SHELLY_LOOKBACK_SEC has no such reading. Use what there is,
        # or read once now, like the GPU fallback. Rough, but 1 Hz readings cannot do better.
        if not kept:
            kept = [power for _, power in readings]
        if not kept:
            reading: tuple[float, float] | None = await self._try_read_system_power()
            if reading is not None:
                kept = [reading[1]]
        if not kept:
            raise RuntimeError(
                f"No Shelly reading from {self.shelly_address} succeeded during the prompt."
            )
        return int(sum(kept) / len(kept))

    # Sync entry point: runs the async version on the object's event loop.
    # Returns TPS, one GPUSummary per GPU, and the average system power (None without a Shelly).
    def run_prompt(
        self, seed: int | None = None
    ) -> tuple[float, list[GPUSummary], int | None]:
        return self.runner.run(self._run_prompt_async(seed))

    async def _run_prompt_async(
        self, seed: int | None
    ) -> tuple[float, list[GPUSummary], int | None]:
        # One entry per sampling tick; each entry holds one GPUSample per GPU.
        samples: list[list[GPUSample]] = []
        # (time.monotonic(), watts) per successful Shelly reading; stays empty without a Shelly.
        system_readings: list[tuple[float, float]] = []
        payload: dict = {
            "messages": [{"role": "user", "content": self.prompt}],
            "max_tokens": self.tokens_limit,
            "temperature": 0.0,
            "top_k": 1,
        }
        # Omitted (not null) when None, so the server picks its own seed.
        if seed is not None:
            payload["seed"] = seed
        start: float = time.monotonic()
        try:
            async_task: asyncio.Task = asyncio.create_task(
                self.http_client.post(
                    "/v1/chat/completions",
                    json=payload,
                )
            )

            response: httpx.Response | None = None
            try:
                while True:
                    done, _ = await asyncio.wait(
                        [async_task], timeout=POWER_SAMPLING_INTERVAL_SEC
                    )
                    if done:
                        response = async_task.result()
                        break

                    gpu_samples, system_reading = await self._take_sample()
                    samples.append(gpu_samples)
                    if system_reading is not None:
                        system_readings.append(system_reading)
            finally:
                # If sampling failed, don't leave the request running on the loop.
                async_task.cancel()

        except httpx.LocalProtocolError:
            # h11's message includes the offending header value, i.e. the API key.
            # "from None" keeps Python from printing the original exception too.
            raise RuntimeError(
                "Invalid HTTP request headers (check the API key file)."
            ) from None

        if response.status_code != 200:
            raise RuntimeError(
                f"API endpoint returned {response.status_code}: {response.text[:500]}"
            )

        # The request finished before the first sampling interval elapsed.
        # Sample once right away: nvidia-smi's power.draw is averaged over a short
        # recent window, so it still mostly reflects the just-finished generation.
        if not samples:
            samples.append(await asyncio.to_thread(self.get_current_state))

        system_power: int | None = (
            await self._system_power_during(start, system_readings)
            if self.shelly_client is not None
            else None
        )
        return self.parse_tps(response.json()), self.summarize(samples), system_power

    # Averages the numeric values over all sampling ticks. P-state is not averaged
    # (an average of P-state numbers means nothing): the most common one wins, ties go to the lower.
    @staticmethod
    def summarize(samples: list[list[GPUSample]]) -> list[GPUSummary]:
        summaries: list[GPUSummary] = []
        for gpu_index in range(len(samples[0])):
            readings: list[GPUSample] = [tick[gpu_index] for tick in samples]
            pstate_counts: Counter[int] = Counter(r.pstate for r in readings)
            summaries.append(
                GPUSummary(
                    power_W=mean_int(readings, "power_W"),
                    clock_graphics_MHz=mean_int(readings, "clock_graphics_MHz"),
                    clock_sm_MHz=mean_int(readings, "clock_sm_MHz"),
                    clock_memory_MHz=mean_int(readings, "clock_memory_MHz"),
                    clock_video_MHz=mean_int(readings, "clock_video_MHz"),
                    pstate=min(pstate_counts, key=lambda p: (-pstate_counts[p], p)),
                )
            )
        return summaries

    # llama.cpp's server measures generation speed itself (excluding prompt processing)
    # and reports it in "timings", an extension other OpenAI-compatible servers don't send.
    @staticmethod
    def parse_tps(body: dict) -> float:
        try:
            return float(body["timings"]["predicted_per_second"])
        except (KeyError, TypeError):
            raise RuntimeError(
                "Response has no timings.predicted_per_second; is the API endpoint a llama.cpp server?"
            ) from None

    # It can warm up for a little more minutes than specified, because it just runs the query until the time is up.
    # It will not kill the last query.
    def warmup(self) -> None:
        log(f"Warming up for at least {self.warmup_minutes} minutes...")
        log("Setting default power limits...")
        self.set_power([x.power_default_limit for x in self.gpus])
        log("Running prompts...")

        start_time: int = int(time.monotonic())
        if not self.dry_run:
            while int(time.monotonic()) < start_time + self.warmup_minutes * 60:
                log(".", end="", flush=True)
                self.run_prompt()
        log(flush=True)

        log(
            f"Warmed up for {int((int(time.monotonic()) - start_time) / 60)} minutes."
        )

    # No-op in dry run, so callers don't need to check.
    def set_power(self, power_values: list[float]):
        if self.dry_run:
            return
        for i, gpu in enumerate(self.gpus):
            self.run_smi(["-i", gpu.uuid, "-pl", str(power_values[i])])

    # Unlike set_power, keeps going when one GPU fails, so every other GPU still
    # gets its limit back. Raises at the end if any GPU could not be restored.
    def restore_power(self) -> None:
        if self.dry_run:
            return
        log(f"Restoring original power limits {self.original_power_limits}...")
        failed: list[str] = []
        for gpu, limit in zip(self.gpus, self.original_power_limits):
            try:
                self.run_smi(["-i", gpu.uuid, "-pl", str(limit)])
            except Exception as e:
                log(f"Failed to restore power limit of {gpu.uuid} to {limit}W: {e}")
                failed.append(gpu.uuid)
        if failed:
            raise RuntimeError(f"Could not restore power limits of {', '.join(failed)}.")

    def gen_power_steps(self, gpus: list[GPU]) -> Iterator[list[int]]:
        if len(gpus) > 0:
            gpu: GPU = gpus.pop()
            # Step down from the default limit, so it is always tested,
            # and stop at the last step that is still >= power_min_limit.
            for power in range(
                gpu.power_default_limit,
                gpu.power_min_limit - 1,
                -self.power_step_W,
            ):
                if len(gpus) > 0:
                    for head in self.gen_power_steps(gpus.copy()):
                        head.append(power)
                        yield head
                else:
                    yield [power]

    def run_analysis(self) -> Iterator[list]:
        for sweep in range(1, self.sweeps + 1):
            log(f"Sweep {sweep} of {self.sweeps}.")
            power_values: Iterator[list[int]] = self.gen_power_steps(self.gpus.copy())

            for power_value in power_values:
                log(
                    f"Setting power limits to {power_value}. Running prompt...",
                    end="",
                    flush=True,
                )
                self.set_power(power_value)
                tps, summaries, system_power = (
                    self.run_prompt(self.seed)
                    if not self.dry_run
                    else (
                        0.0,
                        [GPUSummary(0, 0, 0, 0, 0, 0) for _ in self.gpus],
                        0 if self.shelly_client is not None else None,
                    )
                )

                log(
                    f" TPS={tps:.2f} Power averages={[s.power_W for s in summaries]}"
                    + (f" System power={system_power}" if system_power is not None else "")
                    + f" P-states={[s.pstate for s in summaries]}",
                    flush=True,
                )
                # When the measurement finished, in local time with its UTC offset,
                # e.g. 2026-11-17T14:03:27+01:00.
                timestamp: str = datetime.now().astimezone().isoformat(timespec="seconds")
                # Column order must match csv_header().
                yield (
                    [timestamp]
                    + power_value
                    + [s.power_W for s in summaries]
                    + ([system_power] if system_power is not None else [])
                    + [tps]
                    + [s.clock_graphics_MHz for s in summaries]
                    + [s.clock_sm_MHz for s in summaries]
                    + [s.clock_memory_MHz for s in summaries]
                    + [s.clock_video_MHz for s in summaries]
                    + [s.pstate for s in summaries]
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="LLM power stat",
        description="A set of scripts to measure GPU power settings vs LLM inference performance.",
    )

    parser.add_argument(
        "--api_endpoint",
        type=str,
        required=True,
        help="llama.cpp server API endpoint, e.g. localhost:8080 or https://host/v1. http:// is assumed if no scheme is given.",
    )

    parser.add_argument(
        "--output_file",
        type=str,
        required=False,
        help=textwrap.dedent("""Path to the output CSV file. 
                             It will be created if not exists. 
                             If it exists, rows will simply be added to the bottom.
                             If not set - header will be printed to STDERR, data rows will be printed to STDOUT."""),
    )

    parser.add_argument(
        "--api_key_file",
        type=str,
        required=False,
        help="Path to a file containing API key.",
    )

    parser.add_argument(
        "--nvidia-smi-executable",
        type=str,
        required=False,
        help="Path to the nvidia-smi executable.",
        default=SMI_EXECUTABLE,
    )

    parser.add_argument(
        "--power_step_W",
        type=int,
        required=False,
        help="Size of each power step in Watts.",
        default=10,
    )

    parser.add_argument(
        "--prompt",
        type=str,
        required=False,
        help="Prompt to submit to LLM.",
        default="Run full calculation of Pi using the Chudnovsky series down to 128th digit.",
    )

    parser.add_argument(
        "--tokens_limit",
        type=int,
        required=False,
        help="Max number of tokens to be generated on each test.",
        default=3600,
    )

    parser.add_argument(
        "--warmup_minutes",
        type=int,
        required=False,
        help="Number of minutes to run a warmup queries before starting tests.",
        default=10,
    )

    parser.add_argument(
        "--sweeps",
        type=int,
        required=False,
        help="Number of times to run the full power sweep.",
        default=1,
    )

    parser.add_argument(
        "--shelly_address",
        type=str,
        required=False,
        help="Address of a Shelly Gen2+ smart outlet the whole system is plugged into, e.g. 192.168.1.50. "
        "Adds the average system power to every row. http:// is assumed if no scheme is given.",
    )

    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Dry run.",
    )

    args = parser.parse_args()

    if args.power_step_W <= 0:
        parser.error("--power_step_W must be positive.")
    if args.tokens_limit <= 0:
        parser.error("--tokens_limit must be positive.")
    if args.warmup_minutes < 0:
        parser.error("--warmup_minutes must not be negative.")
    if args.sweeps <= 0:
        parser.error("--sweeps must be positive.")

    log(
        f"Running power vs tokens-per-second test using {to_base_url(args.api_endpoint)} API endpoint."
    )

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, raise_system_exit)

    with LLMPowerStat(
        api_endpoint=args.api_endpoint,
        api_key_file=args.api_key_file,
        nvidia_smi_executable=args.nvidia_smi_executable,
        power_step_W=args.power_step_W,
        prompt=args.prompt,
        tokens_limit=args.tokens_limit,
        warmup_minutes=args.warmup_minutes,
        sweeps=args.sweeps,
        dry_run=args.dry_run,
        shelly_address=args.shelly_address,
    ) as power_stat:
        run(power_stat, args.output_file)


# Matches the row layout from run_analysis(): timestamp, all power limits, all average draws,
# the system power (only with a Shelly), TPS, then the average clocks of every GPU per clock,
# then the P-state of every GPU.
def csv_header(gpu_count: int, system_power: bool = False) -> list[str]:
    gpus = range(gpu_count)
    return (
        ["Timestamp"]
        + [f"GPU{i} power limit W" for i in gpus]
        + [f"GPU{i} avg power W" for i in gpus]
        + (["System avg power W"] if system_power else [])
        + ["TPS"]
        + [f"GPU{i} avg clock.current.graphics MHz" for i in gpus]
        + [f"GPU{i} avg clock.current.sm MHz" for i in gpus]
        + [f"GPU{i} avg clock.current.memory MHz" for i in gpus]
        + [f"GPU{i} avg clock.current.video MHz" for i in gpus]
        + [f"GPU{i} P-state" for i in gpus]
    )


def run(power_stat: LLMPowerStat, output_file: str | None) -> None:
    header: list[str] = csv_header(
        len(power_stat.gpus), system_power=power_stat.shelly_client is not None
    )

    # Open the file before the warmup, so a bad path fails right away rather than after it.
    # Append mode: rows from earlier runs are kept. newline="" is what the csv module expects.
    with (
        open(output_file, "a", newline="")
        if output_file is not None
        else contextlib.nullcontext(sys.stdout)
    ) as out:
        # "\n" rather than the csv module's default "\r\n", matching files from earlier runs.
        writer = csv.writer(out, lineterminator="\n")
        # Only a new (or empty) file gets the header, so appended runs don't repeat it.
        if output_file is not None and out.tell() == 0:
            writer.writerow(header)
            out.flush()

        power_stat.print_gpus()
        if power_stat.warmup_minutes > 0:
            power_stat.warmup()

        if output_file is None:
            log(",".join(header))

        for row in power_stat.run_analysis():
            writer.writerow(row)
            out.flush()


if __name__ == "__main__":
    main()
