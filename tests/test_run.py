"""In-process tests for run(): the full measurement sweep and CSV output."""

import csv
from datetime import datetime

import pytest

import helpers

UUID_0 = "GPU-fake-uuid-0000"
UUID_1 = "GPU-fake-uuid-0001"
# gen_power_steps order for the default fake GPUs with power_step_W=100.
EXPECTED_LIMITS = [[300, 250], [200, 250], [300, 150], [200, 150]]


@pytest.fixture(autouse=True)
def fast_sampling(module, monkeypatch):
    monkeypatch.setattr(module, "POWER_SAMPLING_INTERVAL_SEC", 0.05)
    # Scaled down with the sampling interval, so short fake prompts still have
    # readings both before and after the lookback.
    monkeypatch.setattr(module, "SHELLY_LOOKBACK_SEC", 0.1)


def read_rows(path) -> list[list[str]]:
    return list(csv.reader(path.read_text(encoding="utf-8").splitlines()))


def check_data_rows(rows: list[list[str]], module) -> None:
    assert rows[0] == module.csv_header(2)
    assert len(rows) == 1 + len(EXPECTED_LIMITS)
    for row, limits in zip(rows[1:], EXPECTED_LIMITS):
        datetime.fromisoformat(row[0])  # raises on a bad timestamp
        assert row[1:3] == [str(x) for x in limits]
        assert row[3:5] == ["100", "200"]
        assert row[5] == "33.3"


class TestRun:
    def test_writes_one_row_per_power_combination(self, module, server, make_smi, tmp_path):
        smi = make_smi()
        out = tmp_path / "results.csv"
        with helpers.make_power_stat(module, server=server, power_step_W=100) as ps:
            module.run(ps, str(out))
        check_data_rows(read_rows(out), module)
        # One prompt per combination, and the exit restored the original limits.
        assert len(server.requests) == len(EXPECTED_LIMITS)
        assert smi.sets[-2:] == [(UUID_0, 280.0), (UUID_1, 200.0)]
        assert smi.limits() == {UUID_0: 280.0, UUID_1: 200.0}

    def test_default_is_one_sweep(self, module, server, make_smi, tmp_path):
        make_smi()
        out = tmp_path / "results.csv"
        with helpers.make_power_stat(module, server=server, power_step_W=100) as ps:
            assert ps.sweeps == 1
            module.run(ps, str(out))
        assert len(read_rows(out)) == 1 + len(EXPECTED_LIMITS)

    def test_runs_full_sweep_once_per_sweep_count(self, module, server, make_smi, tmp_path):
        make_smi()
        out = tmp_path / "results.csv"
        with helpers.make_power_stat(
            module, server=server, power_step_W=100, sweeps=3
        ) as ps:
            module.run(ps, str(out))
        rows = read_rows(out)
        assert len(rows) == 1 + 3 * len(EXPECTED_LIMITS)
        # Each sweep repeats the full power order from the default limits.
        limits = [row[1:3] for row in rows[1:]]
        assert limits == [[str(x) for x in combo] for combo in EXPECTED_LIMITS * 3]
        assert len(server.requests) == 3 * len(EXPECTED_LIMITS)

    def test_dry_run_sweeps_write_rows_without_side_effects(self, module, server, make_smi, tmp_path):
        smi = make_smi()
        out = tmp_path / "results.csv"
        with helpers.make_power_stat(
            module, server=server, power_step_W=100, dry_run=True, sweeps=2
        ) as ps:
            module.run(ps, str(out))
        assert len(read_rows(out)) == 1 + 2 * len(EXPECTED_LIMITS)
        assert smi.sets == []
        assert server.requests == []

    def test_every_measured_prompt_uses_the_same_seed(self, module, server, make_smi, tmp_path):
        make_smi()
        out = tmp_path / "results.csv"
        with helpers.make_power_stat(module, server=server, power_step_W=100) as ps:
            module.run(ps, str(out))
            seed = ps.seed
        seeds = [request["json"]["seed"] for request in server.requests]
        assert len(seeds) == len(EXPECTED_LIMITS)
        assert seeds == [seed] * len(EXPECTED_LIMITS)

    def test_appends_to_existing_file_without_repeating_header(self, module, server, make_smi, tmp_path):
        out = tmp_path / "results.csv"
        for _ in range(2):
            make_smi()  # fresh state file per run
            with helpers.make_power_stat(module, server=server, power_step_W=100) as ps:
                module.run(ps, str(out))
        rows = read_rows(out)
        assert rows.count(module.csv_header(2)) == 1
        assert len(rows) == 1 + 2 * len(EXPECTED_LIMITS)

    def test_dry_run_writes_zero_rows_without_side_effects(self, module, server, make_smi, tmp_path):
        smi = make_smi()
        out = tmp_path / "results.csv"
        with helpers.make_power_stat(
            module, server=server, power_step_W=100, dry_run=True
        ) as ps:
            module.run(ps, str(out))
        rows = read_rows(out)
        assert rows[0] == module.csv_header(2)
        for row, limits in zip(rows[1:], EXPECTED_LIMITS):
            # The limit columns still contain the swept values;
            # the measurements are zeros.
            assert row[1:3] == [str(x) for x in limits]
            assert row[3:5] == ["0", "0"]
            assert row[5] == "0.0"
        # No power limits were changed and no prompts were sent.
        assert smi.sets == []
        assert server.requests == []

    def test_shelly_adds_system_power_column(self, module, server, make_smi, shelly, tmp_path):
        make_smi()
        out = tmp_path / "results.csv"
        with helpers.make_power_stat(
            module, server=server, power_step_W=100, shelly=shelly
        ) as ps:
            module.run(ps, str(out))
        rows = read_rows(out)
        assert rows[0] == module.csv_header(2, system_power=True)
        assert len(rows) == 1 + len(EXPECTED_LIMITS)
        for row, limits in zip(rows[1:], EXPECTED_LIMITS):
            assert len(row) == len(rows[0])
            assert row[1:3] == [str(x) for x in limits]
            assert row[3:5] == ["100", "200"]
            assert row[5] == "400"
            assert row[6] == "33.3"

    def test_dry_run_with_shelly_writes_zero_system_power(
        self, module, server, make_smi, shelly, tmp_path
    ):
        smi = make_smi()
        out = tmp_path / "results.csv"
        with helpers.make_power_stat(
            module, server=server, power_step_W=100, dry_run=True, shelly=shelly
        ) as ps:
            module.run(ps, str(out))
        rows = read_rows(out)
        assert rows[0] == module.csv_header(2, system_power=True)
        for row in rows[1:]:
            assert row[5] == "0"
        # Only the startup check reads the Shelly; nothing else is touched.
        assert len(shelly.requests) == 1
        assert smi.sets == []
        assert server.requests == []

    def test_warmup_sets_default_limits_and_sends_no_prompts(self, module, server, make_smi):
        smi = make_smi()
        with helpers.make_power_stat(module, server=server) as ps:
            # 0 minutes: the warmup loop body never runs.
            ps.warmup()
            assert smi.sets == [(UUID_0, 300.0), (UUID_1, 250.0)]
            assert server.requests == []
