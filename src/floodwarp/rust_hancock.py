# SPDX-License-Identifier: AGPL-3.0-only
"""CPU binding for the shared resident Hancock plan and checkpoint contract."""
import operator

# This adapter handles model validation, rebinds, sparse observations and
# durable restart on the host. Only prepare() selects an executable.
from .vulkan_hancock import VulkanHancock


class RustHancock(VulkanHancock):
    """Run complete structured Hancock intervals in the CPU-only Rust worker."""

    backend = "rust_cpu"

    def __init__(self, *, threads=4, device, **options):
        try:
            from gpu_execution.surface_cpu import CpuSurface
        except ImportError as exc:
            raise ImportError("Install the GPU Execution CPU wheel alongside FloodWarp") from exc
        self.threads = operator.index(threads)
        if isinstance(threads, bool) or not 1 <= self.threads <= 256:
            raise ValueError("threads must be between 1 and 256")
        if options.get("implicit_gravity"):
            raise NotImplementedError("This CPU release requires explicit Hancock")
        if options.get("structures") or options.get("routed_contact_infiltration"):
            raise NotImplementedError("Rust CPU does not support structures or routed contact losses")
        super().__init__(device=device, **options)
        self.device = "rust:cpu"
        self._surface = CpuSurface

    def configure_execution(self, *, mode, tile_size=8, dense_fraction=.65):
        if mode not in ("auto", "dense", "compact", "tiles", "sparse"):
            raise ValueError("Choose auto, dense or compact Rust CPU execution")
        if tile_size != 8 or dense_fraction != .65:
            raise ValueError("Warp tile controls do not apply to Rust row segments")
        if self._plan is not None:
            self._bind_inputs()
        self._tiles = self._hybrid = None
        self._requested_mode = mode
        self.execution_mode = "compact" if mode in ("tiles", "sparse") else mode

    def prepare(self):
        self._require_open()
        if self._plan is None:
            state = dict(configuration=self._configuration(), time=self.time, steps=self.steps,
                         initial_volume=self.initial_volume, rain_times=self._times, rain_rates=self._rates,
                         arrays={key: field.numpy() for key, field in self._fields.items()})
            self._plan = self._surface.from_floodwarp(
                state, execution_mode=self.execution_mode, threads=self.threads)
        return self._plan.settings

    def execution_diagnostics(self):
        report = super().execution_diagnostics()
        report["threads"] = self.threads
        if self._plan is not None:
            report.update(self._plan.metrics())
        return report
