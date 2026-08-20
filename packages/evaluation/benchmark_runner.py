"""Performance and Concurrency Latency Benchmark Engine for VocalShield AI."""

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class LatencyBenchmarkReport(BaseModel):
    """Structured performance report capturing latency distributions and SLA compliance."""

    modality: str
    iterations: int
    concurrency: int
    p50_ms: float = Field(..., description="50th percentile (median) latency in ms")
    p90_ms: float = Field(..., description="90th percentile latency in ms")
    p95_ms: float = Field(..., description="95th percentile latency in ms")
    p99_ms: float = Field(..., description="99th percentile latency in ms")
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    throughput_rps: float = Field(..., description="Throughput in requests per second")
    budget_sla_ms: float = Field(..., description="Target SLA upper latency budget in ms")
    passed_sla: bool = Field(..., description="Whether p95 latency is within SLA budget")


class BenchmarkRunner:
    """Automated benchmark harness evaluating latency distributions under concurrent load."""

    @staticmethod
    def run_benchmark(
        task_fn: Callable[[], Any],
        iterations: int = 50,
        budget_sla_ms: float = 500.0,
        modality_name: str = "Inference Pipeline",
        concurrency: int = 1,
    ) -> LatencyBenchmarkReport:
        """Execute task_fn repeatedly and measure statistical latency metrics."""
        # 1. Warmup
        for _ in range(min(5, iterations)):
            task_fn()

        latencies: list[float] = []

        t_start_total = time.perf_counter()

        if concurrency <= 1:
            for _ in range(iterations):
                t0 = time.perf_counter()
                task_fn()
                latencies.append((time.perf_counter() - t0) * 1000.0)
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                def worker() -> float:
                    t0 = time.perf_counter()
                    task_fn()
                    return (time.perf_counter() - t0) * 1000.0

                futures = [executor.submit(worker) for _ in range(iterations)]
                latencies = [f.result() for f in futures]

        total_elapsed = time.perf_counter() - t_start_total
        throughput = iterations / max(total_elapsed, 1e-6)

        p50 = float(np.percentile(latencies, 50))
        p90 = float(np.percentile(latencies, 90))
        p95 = float(np.percentile(latencies, 95))
        p99 = float(np.percentile(latencies, 99))
        mean = float(np.mean(latencies))
        std = float(np.std(latencies))
        min_v = float(np.min(latencies))
        max_v = float(np.max(latencies))

        passed = p95 <= budget_sla_ms

        report = LatencyBenchmarkReport(
            modality=modality_name,
            iterations=iterations,
            concurrency=concurrency,
            p50_ms=round(p50, 2),
            p90_ms=round(p90, 2),
            p95_ms=round(p95, 2),
            p99_ms=round(p99, 2),
            mean_ms=round(mean, 2),
            std_ms=round(std, 2),
            min_ms=round(min_v, 2),
            max_ms=round(max_v, 2),
            throughput_rps=round(throughput, 2),
            budget_sla_ms=budget_sla_ms,
            passed_sla=passed,
        )

        BenchmarkRunner.print_report(report)
        return report

    @staticmethod
    def print_report(report: LatencyBenchmarkReport) -> None:
        """Print formatted ASCII latency benchmark summary."""
        status_sym = "[PASS]" if report.passed_sla else "[FAIL]"
        print("\n========================================================")
        print(f" [REPORT] BENCHMARK: {report.modality.upper()} ({status_sym})")
        print("========================================================")
        print(f" Iterations   : {report.iterations} requests (Concurrency: {report.concurrency})")
        print(f" Throughput   : {report.throughput_rps} req/sec")
        print(f" Mean Latency : {report.mean_ms} ms (+/- {report.std_ms} ms)")
        print(f" p50 (Median) : {report.p50_ms} ms")
        print(f" p90          : {report.p90_ms} ms")
        print(f" p95          : {report.p95_ms} ms  [SLA Budget: {report.budget_sla_ms} ms]")
        print(f" p99          : {report.p99_ms} ms")
        print(f" Min / Max    : {report.min_ms} ms / {report.max_ms} ms")
        print("========================================================\n")
