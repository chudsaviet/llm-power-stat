# llm-power-stat

Measures how GPU power limits affect LLM inference speed.

For every combination of per-GPU power limits, the script:

1. sets the limits with `nvidia-smi -pl`,
2. sends one prompt to a running **llama.cpp** server (`llama-server`),
3. samples the real power draw, clocks and P-state of every GPU about once per second while the prompt runs,
4. writes one CSV row: timestamp, power limits, average power draw, tokens per second (TPS), average clocks and P-state of every GPU.

The power limits are swept **downward**: each GPU goes from its default limit to its minimum limit in steps of `--power_step_W` (the default limit is always tested, and the script never goes above it). GPU 0 changes fastest, so every combination is covered.

At the end of the run — and on any error, Ctrl+C, SIGTERM or SIGHUP — every GPU's power limit is restored to the value it had before the script started.

## Output

CSV, comma-separated, one row per measurement. Column order for N GPUs:

```
Timestamp, GPU0 power limit W ... GPU(N-1) power limit W, GPU0 avg power W ... GPU(N-1) avg power W, TPS, GPU0 avg clock.current.graphics MHz ... GPU(N-1) avg clock.current.graphics MHz, GPU0 avg clock.current.sm MHz ... GPU(N-1) avg clock.current.sm MHz, GPU0 avg clock.current.memory MHz ... GPU(N-1) avg clock.current.memory MHz, GPU0 avg clock.current.video MHz ... GPU(N-1) avg clock.current.video MHz, GPU0 P-state ... GPU(N-1) P-state
```

With `--shelly_address`, a `System avg power W` column is added right after the GPU power columns (before `TPS`): the average wall power of the whole machine during the prompt, read from the Shelly outlet the machine is plugged into. It includes the CPU, RAM, fans and PSU losses, which `nvidia-smi` does not see.

Clocks are the average `clocks.current.{graphics,sm,memory,video}` in MHz over the prompt. The P-state column is the most common P-state seen during the prompt (`P8` is written as `8`); P-states are not averaged.

Example with 2 GPUs:

```csv
Timestamp,GPU0 power limit W,GPU1 power limit W,GPU0 avg power W,GPU1 avg power W,TPS,GPU0 avg clock.current.graphics MHz,GPU1 avg clock.current.graphics MHz,GPU0 avg clock.current.sm MHz,GPU1 avg clock.current.sm MHz,GPU0 avg clock.current.memory MHz,GPU1 avg clock.current.memory MHz,GPU0 avg clock.current.video MHz,GPU1 avg clock.current.video MHz,GPU0 P-state,GPU1 P-state
2026-11-17T14:48:23-08:00,300,250,287,241,33.3,1995,1995,1995,1995,6501,6501,1950,1950,2,2
```

- `Timestamp` is ISO 8601 in local time with UTC offset, taken when the prompt finished.
- `TPS` comes from llama.cpp's own measurement (`timings.predicted_per_second`), excluding prompt processing. llama.cpp is the only supported server.
- With `--output_file` the file is **appended**; the header is written only if the file is new or empty.
- Without `--output_file`, data rows go to STDOUT (safe to pipe) and all diagnostics, including the header, go to STDERR.

## Requirements

- Linux with NVIDIA GPUs and `nvidia-smi`
- Python **3.11 or newer**
- A running llama.cpp server (`llama-server`)
- Root (or equivalent permission) — setting power limits with `nvidia-smi -pl` usually needs it

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
# Safe check: changes no power limits and sends no prompts.
.venv/bin/python llm-power-stat.py --api_endpoint localhost:8080 --warmup_minutes 0 --dry_run

# Real run, writing to a CSV file.
sudo .venv/bin/python llm-power-stat.py --api_endpoint localhost:8080 --output_file results.csv
```

`--api_endpoint` accepts `localhost:8080`, `http://host:8080` and OpenAI-style `http://host:8080/v1` (a trailing `/v1` is dropped; `http://` is assumed if no scheme is given).

### Options

| Option | Default | Meaning |
|---|---|---|
| `--api_endpoint` | required | llama.cpp server address. |
| `--output_file` | none | CSV file. Rows are appended. Without it, rows go to STDOUT and the header to STDERR. |
| `--api_key_file` | none | File containing the API key, sent as `Authorization: Bearer <key>`. |
| `--nvidia-smi-executable` | `/usr/bin/nvidia-smi` | Path to `nvidia-smi`. |
| `--power_step_W` | `10` | Watts between tested power limits. Must be > 0. |
| `--prompt` | Pi calculation prompt | Prompt sent for every measurement. |
| `--tokens_limit` | `3600` | `max_tokens` for each prompt. Must be > 0. |
| `--warmup_minutes` | `10` | Minutes of prompts at default power before measuring. Must be >= 0. |
| `--sweeps` | `1` | Number of times the full power sweep is repeated. Must be > 0. |
| `--shelly_address` | none | Address of a Shelly Gen2+ smart outlet (Gen2, Gen3, Gen4) that the whole system is plugged into, e.g. `192.168.1.50`. Adds a `System avg power W` column. |
| `--dry_run` | off | Do not change power limits and do not send prompts. Rows contain zeros. |

## Notes

- The script restores the original power limits on every normal or interrupted exit. The only cases where restore is impossible are `kill -9`, a Python crash and power loss.
- Warmup runs at the GPUs' default power limits before the sweep starts.
- The API key file is read once at startup and is never printed, including in error messages.
- The Shelly is read from its local HTTP API (`/rpc/Switch.GetStatus?id=0`, field `apower`), about once per second together with `nvidia-smi`. It is read once at startup, also in dry run, so a wrong address fails right away. During a prompt, a failed reading is logged and skipped; the prompt fails only if no reading succeeds. Readings taken in the first 2 s of a prompt are not used, because the Shelly's ~1 s average may still include the idle time before the prompt. Shelly authentication is not supported: turn it off on the device. The API key is never sent to the Shelly.
- Do not append a run with `--shelly_address` to a CSV file written without it, or the other way around: the columns would not match.

## Testing

The test suite runs the whole program against a fake `nvidia-smi` and a fake llama.cpp server — no GPUs, no server and no root needed:

```bash
.venv/bin/python -m pytest tests/ -v
```

## License

[MIT](LICENSE) © 2026 Timofei Korostelev
