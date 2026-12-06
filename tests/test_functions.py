"""Tests for the pure functions: to_base_url, csv_header, parse_tps, gen_power_steps."""

import pytest


class TestToBaseUrl:
    @pytest.mark.parametrize(
        ("endpoint", "expected"),
        [
            ("localhost:8080", "http://localhost:8080"),
            ("127.0.0.1:8080", "http://127.0.0.1:8080"),
            ("http://host:8080", "http://host:8080"),
            ("http://host:8080/", "http://host:8080"),
            ("http://host:8080/v1", "http://host:8080"),
            ("http://host:8080/v1/", "http://host:8080"),
            ("https://host:8443/v1", "https://host:8443"),
        ],
    )
    def test_to_base_url(self, module, endpoint, expected):
        assert module.to_base_url(endpoint) == expected


class TestCsvHeader:
    def test_csv_header_matches_row_layout(self, module):
        assert module.csv_header(1) == [
            "Timestamp",
            "GPU0 power limit W",
            "GPU0 avg power W",
            "TPS",
            "GPU0 avg clock.current.graphics MHz",
            "GPU0 avg clock.current.sm MHz",
            "GPU0 avg clock.current.memory MHz",
            "GPU0 avg clock.current.video MHz",
            "GPU0 P-state",
        ]
        assert module.csv_header(2) == [
            "Timestamp",
            "GPU0 power limit W",
            "GPU1 power limit W",
            "GPU0 avg power W",
            "GPU1 avg power W",
            "TPS",
            "GPU0 avg clock.current.graphics MHz",
            "GPU1 avg clock.current.graphics MHz",
            "GPU0 avg clock.current.sm MHz",
            "GPU1 avg clock.current.sm MHz",
            "GPU0 avg clock.current.memory MHz",
            "GPU1 avg clock.current.memory MHz",
            "GPU0 avg clock.current.video MHz",
            "GPU1 avg clock.current.video MHz",
            "GPU0 P-state",
            "GPU1 P-state",
        ]
        # 1 timestamp + 3 limits + 3 avg power + TPS + 4 clocks x 3 GPUs + 3 P-states.
        assert len(module.csv_header(3)) == 1 + 3 + 3 + 1 + 4 * 3 + 3
        assert len(set(module.csv_header(3))) == len(module.csv_header(3))

    def test_csv_header_with_system_power(self, module):
        header = module.csv_header(2, system_power=True)
        assert header[:6] == [
            "Timestamp",
            "GPU0 power limit W",
            "GPU1 power limit W",
            "GPU0 avg power W",
            "GPU1 avg power W",
            "System avg power W",
        ]
        assert header[6] == "TPS"
        assert header == module.csv_header(2)[:5] + ["System avg power W"] + module.csv_header(2)[5:]


class TestParseTps:
    def test_valid(self, module):
        assert (
            module.LLMPowerStat.parse_tps({"timings": {"predicted_per_second": 33.3}})
            == 33.3
        )
        assert module.LLMPowerStat.parse_tps({"timings": {"predicted_per_second": 42}}) == 42.0

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"timings": {}},
            {"timings": {"predicted_per_second": None}},
        ],
    )
    def test_missing_or_invalid_raises(self, module, body):
        with pytest.raises(RuntimeError, match="llama.cpp"):
            module.LLMPowerStat.parse_tps(body)


class TestGenPowerSteps:
    @staticmethod
    def gpu(module, default: int, minimum: int):
        return module.GPU(
            model_name="fake",
            uuid=f"GPU-{default}-{minimum}",
            power_default_limit=default,
            power_min_limit=minimum,
        )

    def steps(self, module, gpus, step: int) -> list[list[int]]:
        # gen_power_steps only reads self.power_step_W (and recurses into
        # itself), so an instance created without __init__ is enough.
        owner = module.LLMPowerStat.__new__(module.LLMPowerStat)
        owner.power_step_W = step
        # run_analysis() passes a copy; gen_power_steps consumes the list it is given.
        return list(owner.gen_power_steps(list(gpus)))

    def test_two_gpus_agents_md_example(self, module):
        gpus = [self.gpu(module, 300, 200), self.gpu(module, 250, 150)]
        assert self.steps(module, gpus, 100) == [
            [300, 250],
            [200, 250],
            [300, 150],
            [200, 150],
        ]

    def test_single_gpu(self, module):
        gpus = [self.gpu(module, 300, 200)]
        assert self.steps(module, gpus, 100) == [[300], [200]]

    def test_step_larger_than_range(self, module):
        gpus = [self.gpu(module, 300, 200)]
        assert self.steps(module, gpus, 1000) == [[300]]

    def test_default_equal_to_min(self, module):
        gpus = [self.gpu(module, 300, 300)]
        assert self.steps(module, gpus, 50) == [[300]]

    def test_three_gpus_order_and_bounds(self, module):
        gpus = [
            self.gpu(module, 300, 200),  # 300, 200
            self.gpu(module, 250, 150),  # 250, 150
            self.gpu(module, 300, 200),  # 300, 200
        ]
        steps = self.steps(module, gpus, 100)
        # The default limit is the first value on every axis.
        assert steps[0] == [300, 250, 300]
        # GPU 0 changes fastest: its value alternates every step.
        assert [s[0] for s in steps] == [300, 200] * 4
        # 2 * 2 * 2 combinations, all within [min, default].
        assert len(steps) == 8
        allowed = [
            {300, 200},
            {250, 150},
            {300, 200},
        ]
        for step in steps:
            for i, value in enumerate(step):
                assert value in allowed[i]

    def test_input_list_survives_when_a_copy_is_passed(self, module):
        gpus = [self.gpu(module, 300, 200)]
        self.steps(module, gpus, 100)
        assert len(gpus) == 1


class TestSummarize:
    @staticmethod
    def reading(module, power: float, clock: float, pstate: int):
        return module.GPUSample(power, clock, clock, clock, clock, pstate)

    def test_averages_numbers_and_truncates_to_int(self, module):
        samples = [
            [self.reading(module, 100.0, 1000.0, 0)],
            [self.reading(module, 101.5, 1001.0, 0)],
        ]
        (summary,) = module.LLMPowerStat.summarize(samples)
        assert summary.power_W == 100
        assert summary.clock_graphics_MHz == 1000
        assert summary.clock_video_MHz == 1000

    def test_pstate_is_most_common_not_averaged(self, module):
        # Averaging P0, P8, P8 would give 5; the most common P-state is P8.
        samples = [
            [self.reading(module, 1.0, 1.0, 0)],
            [self.reading(module, 1.0, 1.0, 8)],
            [self.reading(module, 1.0, 1.0, 8)],
        ]
        (summary,) = module.LLMPowerStat.summarize(samples)
        assert summary.pstate == 8

    def test_pstate_tie_goes_to_lower_number(self, module):
        samples = [
            [self.reading(module, 1.0, 1.0, 8)],
            [self.reading(module, 1.0, 1.0, 2)],
        ]
        (summary,) = module.LLMPowerStat.summarize(samples)
        assert summary.pstate == 2

    def test_one_summary_per_gpu_in_order(self, module):
        samples = [
            [self.reading(module, 10.0, 1.0, 1), self.reading(module, 20.0, 1.0, 5)],
        ]
        summaries = module.LLMPowerStat.summarize(samples)
        assert [s.power_W for s in summaries] == [10, 20]
        assert [s.pstate for s in summaries] == [1, 5]
