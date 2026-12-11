"""Non-blocking background GPU collector using NVML with nvidia-smi fallback."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GpuProcessInfo:
    pid: int
    used_memory_mb: int


@dataclass(slots=True)
class GpuDeviceInfo:
    index: int
    name: str
    uuid: str
    total_vram_mb: int
    used_vram_mb: int
    free_vram_mb: int
    gpu_utilization_pct: float
    memory_utilization_pct: float
    temperature_c: float | None = None
    power_watts: float | None = None
    processes: list[GpuProcessInfo] = field(default_factory=list)


@dataclass(slots=True)
class GpuSnapshot:
    available: bool
    source: str
    collected_at: str
    devices: list[GpuDeviceInfo] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "source": self.source,
            "collected_at": self.collected_at,
            "device_count": len(self.devices),
            "devices": [asdict(d) for d in self.devices],
            "error": self.error,
        }


def parse_nvidia_smi_csv(stdout: str) -> list[GpuDeviceInfo]:
    """Parse nvidia-smi CSV output safely into typed GpuDeviceInfo objects."""
    devices: list[GpuDeviceInfo] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue

        def _int(val: str) -> int:
            try:
                return int(float(val))
            except ValueError:
                return 0

        def _float_opt(val: str) -> float | None:
            if not val or val.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
                return None
            try:
                return round(float(val), 2)
            except ValueError:
                return None

        total_mb = _int(parts[3])
        used_mb = _int(parts[4])
        free_mb = _int(parts[5])
        mem_util = round((used_mb / total_mb) * 100.0, 2) if total_mb > 0 else 0.0
        devices.append(
            GpuDeviceInfo(
                index=_int(parts[0]),
                name=parts[1],
                uuid=parts[2],
                total_vram_mb=total_mb,
                used_vram_mb=used_mb,
                free_vram_mb=free_mb,
                gpu_utilization_pct=_float_opt(parts[6]) or 0.0,
                memory_utilization_pct=_float_opt(parts[7]) or mem_util,
                temperature_c=_float_opt(parts[8]),
                power_watts=_float_opt(parts[9]) if len(parts) > 9 else None,
            )
        )
    return devices


class GpuMonitor:
    """Non-blocking cached GPU monitor that never stalls API requests on hardware queries."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        poll_interval_seconds: float = 10.0,
        command_timeout_seconds: float = 3.0,
    ) -> None:
        self.enabled = enabled
        self.poll_interval_seconds = poll_interval_seconds
        self.command_timeout_seconds = command_timeout_seconds
        self._snapshot: GpuSnapshot = GpuSnapshot(
            available=False,
            source="none",
            collected_at=datetime.now(UTC).isoformat(),
            devices=[],
            error="not_collected_yet" if enabled else "gpu_monitoring_disabled",
        )
        self._task: asyncio.Task[None] | None = None

    def get_snapshot(self) -> GpuSnapshot:
        """Return the latest cached GPU telemetry immediately without blocking."""
        return self._snapshot

    async def start(self) -> None:
        if not self.enabled or self._task is not None:
            return
        await self.collect_once()
        self._task = asyncio.create_task(self._poll_loop(), name="axiomdev-gpu-monitor")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _poll_loop(self) -> None:
        while True:
            await asyncio.sleep(self.poll_interval_seconds)
            try:
                await self.collect_once()
            except Exception:
                logger.exception("GPU monitor background poll error")

    async def collect_once(self) -> GpuSnapshot:
        """Collect GPU metrics using NVML first, then nvidia-smi with strict timeout."""
        now = datetime.now(UTC).isoformat()
        if not self.enabled:
            self._snapshot = GpuSnapshot(
                available=False,
                source="none",
                collected_at=now,
                error="gpu_monitoring_disabled",
            )
            return self._snapshot

        nvml_snapshot = await self._try_nvml(now)
        if nvml_snapshot is not None:
            self._snapshot = nvml_snapshot
            return nvml_snapshot

        smi_snapshot = await self._try_nvidia_smi(now)
        if smi_snapshot is not None:
            self._snapshot = smi_snapshot
            return smi_snapshot

        self._snapshot = GpuSnapshot(
            available=False,
            source="none",
            collected_at=now,
            devices=[],
            error="no_nvidia_gpu_detected",
        )
        return self._snapshot

    async def _try_nvml(self, collected_at: str) -> GpuSnapshot | None:
        try:
            import pynvml  # type: ignore[import-not-found]
        except ImportError:
            return None

        def _query_sync() -> list[GpuDeviceInfo]:
            pynvml.nvmlInit()
            try:
                count = pynvml.nvmlDeviceGetCount()
                result: list[GpuDeviceInfo] = []
                for idx in range(count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    name = pynvml.nvmlDeviceGetName(handle)
                    uuid = pynvml.nvmlDeviceGetUUID(handle)
                    temp = float(
                        pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                    )
                    try:
                        power_w = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 2)
                    except Exception:  # noqa: BLE001
                        power_w = None
                    procs: list[GpuProcessInfo] = []
                    with contextlib.suppress(Exception):
                        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                            procs.append(
                                GpuProcessInfo(
                                    pid=int(p.pid),
                                    used_memory_mb=int((p.usedGpuMemory or 0) // (1024 * 1024)),
                                )
                            )
                    result.append(
                        GpuDeviceInfo(
                            index=idx,
                            name=name.decode() if isinstance(name, bytes) else str(name),
                            uuid=uuid.decode() if isinstance(uuid, bytes) else str(uuid),
                            total_vram_mb=int(mem.total // (1024 * 1024)),
                            used_vram_mb=int(mem.used // (1024 * 1024)),
                            free_vram_mb=int(mem.free // (1024 * 1024)),
                            gpu_utilization_pct=float(util.gpu),
                            memory_utilization_pct=float(util.memory),
                            temperature_c=temp,
                            power_watts=power_w,
                            processes=procs,
                        )
                    )
                return result
            finally:
                with contextlib.suppress(Exception):
                    pynvml.nvmlShutdown()

        try:
            devices = await asyncio.wait_for(
                asyncio.to_thread(_query_sync),
                timeout=self.command_timeout_seconds,
            )
            return GpuSnapshot(
                available=len(devices) > 0,
                source="nvml",
                collected_at=collected_at,
                devices=devices,
                error=None if devices else "zero_gpus_reported",
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("NVML unavailable: %s", type(exc).__name__)
            return None

    async def _try_nvidia_smi(self, collected_at: str) -> GpuSnapshot | None:
        binary = shutil.which("nvidia-smi")
        if not binary:
            return None
        query = (
            "index,name,uuid,memory.total,memory.used,memory.free,"
            "utilization.gpu,utilization.memory,temperature.gpu,power.draw"
        )
        proc = await asyncio.create_subprocess_exec(
            binary,
            f"--query-gpu={query}",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.command_timeout_seconds,
            )
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            return GpuSnapshot(
                available=False,
                source="nvidia-smi",
                collected_at=collected_at,
                error="nvidia_smi_timeout",
            )

        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="ignore").strip()[:200]
            return GpuSnapshot(
                available=False,
                source="nvidia-smi",
                collected_at=collected_at,
                error=f"nvidia_smi_failed:{err or proc.returncode}",
            )

        devices = parse_nvidia_smi_csv(stdout.decode("utf-8", errors="ignore"))
        return GpuSnapshot(
            available=len(devices) > 0,
            source="nvidia-smi",
            collected_at=collected_at,
            devices=devices,
            error=None if devices else "zero_gpus_reported",
        )
