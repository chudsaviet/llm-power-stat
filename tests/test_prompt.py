"""Tests for run_prompt() against the fake nvidia-smi and the fake llama.cpp server."""

import time

import pytest

import helpers


@pytest.fixture(autouse=True)
def fast_sampling(module, monkeypatch):
    # The real 1s sampling interval would make the suite slow; the value is a
    # module global read at call time, so patching it is safe.
    monkeypatch.setattr(module, "POWER_SAMPLING_INTERVAL_SEC", 0.05)
    # Scaled down with the sampling interval, so short fake prompts still have
    # readings both before and after the lookback.
    monkeypatch.setattr(module, "SHELLY_LOOKBACK_SEC", 0.1)


class TestRunPrompt:
    def test_returns_tps_and_average_power(self, module, server, make_smi):
        make_smi()
        with helpers.make_power_stat(
            module, server=server, prompt="Count to ten.", tokens_limit=42
        ) as ps:
            tps, summaries, system_power = ps.run_prompt()
        assert tps == 33.3
        assert system_power is None  # no Shelly configured
        assert [s.power_W for s in summaries] == [100, 200]
        assert [s.clock_graphics_MHz for s in summaries] == [1500, 1200]
        assert [s.clock_sm_MHz for s in summaries] == [1500, 1200]
        assert [s.clock_memory_MHz for s in summaries] == [7000, 6000]
        assert [s.clock_video_MHz for s in summaries] == [1300, 1100]
        assert [s.pstate for s in summaries] == [2, 8]

    def test_sends_prompt_and_tokens_limit(self, module, server, make_smi):
        make_smi()
        with helpers.make_power_stat(
            module, server=server, prompt="Count to ten.", tokens_limit=42
        ) as ps:
            ps.run_prompt()
        request = server.requests[0]
        assert request["path"] == "/v1/chat/completions"
        assert request["json"]["messages"] == [{"role": "user", "content": "Count to ten."}]
        assert request["json"]["max_tokens"] == 42

    def test_sends_deterministic_sampling_settings(self, module, server, make_smi):
        make_smi()
        with helpers.make_power_stat(module, server=server) as ps:
            ps.run_prompt()
        assert server.requests[0]["json"]["temperature"] == 0.0
        assert server.requests[0]["json"]["top_k"] == 1

    def test_seed_sent_when_given(self, module, server, make_smi):
        make_smi()
        with helpers.make_power_stat(module, server=server) as ps:
            ps.run_prompt(seed=12345)
        assert server.requests[0]["json"]["seed"] == 12345

    def test_seed_omitted_when_not_given(self, module, server, make_smi):
        # Warmup calls run_prompt() without a seed; the key must be absent, not null.
        make_smi()
        with helpers.make_power_stat(module, server=server) as ps:
            ps.run_prompt()
        assert "seed" not in server.requests[0]["json"]

    def test_samples_power_while_request_runs(self, module, server, make_smi):
        # Counting draws: each sample is 10 W higher than the previous one, so an
        # exact match with the logged mean proves the samples were averaged,
        # not just "the last reading".
        gpus = helpers.default_gpus()
        for gpu in gpus:
            gpu["draw_step"] = 10
        smi = make_smi(gpus)
        server.delay = 0.25
        with helpers.make_power_stat(module, server=server) as ps:
            tps, summaries, system_power = ps.run_prompt()
        assert tps == 33.3
        # Averages are per GPU, in list order.
        for i, gpu in enumerate(gpus):
            samples = smi.draws(gpu["uuid"])
            assert len(samples) >= 2
            assert summaries[i].power_W == int(sum(samples) / len(samples))

    def test_non_200_raises(self, module, server, make_smi):
        make_smi()
        server.status = 500
        with helpers.make_power_stat(module, server=server) as ps:
            with pytest.raises(RuntimeError, match="500"):
                ps.run_prompt()

    def test_missing_timings_raises(self, module, server, make_smi):
        make_smi()
        server.body = {"choices": [{"message": {"content": "hi"}}]}
        with helpers.make_power_stat(module, server=server) as ps:
            with pytest.raises(RuntimeError, match="llama.cpp"):
                ps.run_prompt()


class TestShelly:
    def test_system_power_averages_readings_after_lookback(
        self, module, server, make_smi, shelly
    ):
        # Rising readings: an exact match with the mean proves averaging.
        shelly.apower_step = 10.0
        make_smi()
        server.delay = 0.5
        with helpers.make_power_stat(module, server=server, shelly=shelly) as ps:
            first = len(shelly.readings)  # skip the startup check
            begin = time.monotonic()
            tps, summaries, system_power = ps.run_prompt()
        assert tps == 33.3
        times = shelly.times[first:]
        readings = shelly.readings[first:]
        # Readings within SHELLY_LOOKBACK_SEC of the start may describe the time before the prompt.
        kept = [p for t, p in zip(times, readings) if t >= begin + module.SHELLY_LOOKBACK_SEC]
        assert 2 <= len(kept) < len(readings)
        assert system_power == int(sum(kept) / len(kept))

    def test_short_prompt_uses_early_readings(self, module, server, make_smi, shelly, monkeypatch):
        # Prompt shorter than the lookback: every reading is early, so all of them are used.
        monkeypatch.setattr(module, "SHELLY_LOOKBACK_SEC", 10.0)
        shelly.apower_step = 10.0
        make_smi()
        server.delay = 0.3
        with helpers.make_power_stat(module, server=server, shelly=shelly) as ps:
            first = len(shelly.readings)
            _, _, system_power = ps.run_prompt()
        readings = shelly.readings[first:]
        assert len(readings) >= 2
        assert system_power == int(sum(readings) / len(readings))

    def test_fast_request_reads_once_after_it(self, module, server, make_smi, shelly):
        # A reply faster than one sampling interval has no reading during the prompt.
        make_smi()
        with helpers.make_power_stat(module, server=server, shelly=shelly) as ps:
            first = len(shelly.readings)
            _, _, system_power = ps.run_prompt()
        assert len(shelly.readings) == first + 1
        assert system_power == 400

    def test_failed_reading_is_skipped(self, module, server, make_smi, shelly, capsys):
        shelly.apower_step = 10.0
        # Request 0 is the startup check; fail the first two readings of the prompt.
        shelly.fail_requests = {1, 2}
        make_smi()
        server.delay = 0.5
        with helpers.make_power_stat(module, server=server, shelly=shelly) as ps:
            tps, _, system_power = ps.run_prompt()
        assert tps == 33.3
        assert system_power is not None
        assert "Skipped a Shelly reading" in capsys.readouterr().err

    def test_no_successful_reading_raises(self, module, server, make_smi, shelly):
        make_smi()
        server.delay = 0.3
        with helpers.make_power_stat(module, server=server, shelly=shelly) as ps:
            shelly.status = 401
            with pytest.raises(RuntimeError, match="No Shelly reading"):
                ps.run_prompt()

    def test_reads_switch_status_without_api_key(
        self, module, server, make_smi, shelly, tmp_path
    ):
        key_file = tmp_path / "key.txt"
        key_file.write_text("sk-test-123\n", encoding="utf-8")
        make_smi()
        with helpers.make_power_stat(
            module, server=server, shelly=shelly, api_key_file=str(key_file)
        ) as ps:
            ps.run_prompt()
        assert shelly.requests
        for request in shelly.requests:
            assert request["path"] == "/rpc/Switch.GetStatus?id=0"
            assert "authorization" not in request["headers"]

    def test_checked_at_startup(self, module, server, make_smi, shelly):
        make_smi()
        with helpers.make_power_stat(module, server=server, shelly=shelly):
            assert len(shelly.requests) == 1
        assert server.requests == []

    def test_unreachable_fails_at_startup(self, module, server, make_smi):
        make_smi()
        dead = helpers.FakeShelly()
        dead.stop()
        with pytest.raises(RuntimeError, match="Cannot read the Shelly"):
            helpers.make_power_stat(module, server=server, shelly=dead)

    def test_failed_startup_check_is_not_skipped(self, module, server, make_smi, shelly):
        # Only readings during a prompt are tolerated; a bad Shelly fails before any work.
        make_smi()
        shelly.status = 500
        with pytest.raises(RuntimeError, match="500"):
            helpers.make_power_stat(module, server=server, shelly=shelly)

    def test_missing_apower_fails_at_startup(self, module, server, make_smi, shelly):
        make_smi()
        shelly.body = {"id": 0, "output": True}
        with pytest.raises(RuntimeError, match="apower"):
            helpers.make_power_stat(module, server=server, shelly=shelly)


class TestApiKey:
    def test_key_file_not_sent_means_no_auth_header(self, module, server, make_smi):
        make_smi()
        with helpers.make_power_stat(module, server=server) as ps:
            ps.run_prompt()
        assert "authorization" not in server.requests[0]["headers"]

    def test_key_sent_as_bearer_header_with_newline_stripped(self, module, server, make_smi, tmp_path):
        key_file = tmp_path / "key.txt"
        key_file.write_text("sk-test-123\n", encoding="utf-8")
        make_smi()
        with helpers.make_power_stat(module, server=server, api_key_file=str(key_file)) as ps:
            ps.run_prompt()
        assert server.requests[0]["headers"]["authorization"] == "Bearer sk-test-123"

    def test_non_printable_key_rejected_early(self, module, server, make_smi, tmp_path):
        key_file = tmp_path / "key.txt"
        key_file.write_text("bad\nkey\n", encoding="utf-8")
        make_smi()
        with pytest.raises(ValueError, match="non-printable") as excinfo:
            helpers.make_power_stat(module, server=server, api_key_file=str(key_file))
        # The key itself must never appear in the error message.
        assert "bad\nkey" not in str(excinfo.value)
