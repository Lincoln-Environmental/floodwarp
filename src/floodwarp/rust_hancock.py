# SPDX-License-Identifier: AGPL-3.0-only
"""CPU binding for the shared resident Hancock plan and checkpoint contract."""
import operator

# This adapter handles model validation, rebinds, sparse observations and
# durable restart on the host. Only prepare() selects an executable.
from .vulkan_hancock import VulkanHancock


class RustHancock(VulkanHancock):
    """Run complete structured Hancock intervals in the CPU-only Rust worker."""

    backend = "rust_cpu"
    _gravity_modes = ("dense", "compact", "auto")

    def __init__(self, *, threads=4, device, pressure_layout="auto", pressure_solver="pcg",
                 execution_mode="auto", **options):
        try:
            from gpu_execution.surface_cpu import CpuSurface
        except ImportError as exc:
            raise ImportError("Install the GPU Execution CPU wheel alongside FloodWarp") from exc
        self.threads = threads
        if pressure_layout not in ("auto", "dense", "packed") or pressure_solver not in ("pcg", "chebyshev"):
            raise ValueError("Invalid pressure layout or solver")
        if options.get("implicit_gravity") and not hasattr(CpuSurface, "pressure_system"):
            raise RuntimeError("Update GPU Execution to the CPU release with gravity projection")
        self.pressure_layout = pressure_layout
        self.pressure_solver = pressure_solver
        if options.get("structures") or options.get("routed_contact_infiltration"):
            raise NotImplementedError("Rust CPU does not support structures or routed contact losses")
        options.setdefault("compact_step", True)
        super().__init__(device=device, execution_mode=execution_mode, **options)
        self.device = "rust:cpu"
        self._surface = CpuSurface

    @property
    def threads(self):
        return self._threads

    @threads.setter
    def threads(self, value):
        count = operator.index(value)
        if isinstance(value, bool) or not 1 <= count <= 256:
            raise ValueError("threads must be between 1 and 256")
        if getattr(self, "_plan", None) is not None and self._threads != count:
            raise RuntimeError("Select threads before preparing a resident worker")
        self._threads = count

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

    def prepare(self, *, linearize=False):
        self._require_open()
        if linearize and (self._gravity or self.execution_mode == "compact"):
            raise ValueError("Rust hydraulic derivatives require dense explicit Hancock")
        if self._plan is None:
            state = dict(configuration=self._configuration(), time=self.time, steps=self.steps,
                         initial_volume=self.initial_volume, rain_times=self._times, rain_rates=self._rates,
                         arrays={key: field.numpy() for key, field in self._fields.items()})
            options = dict(execution_mode=self.execution_mode, threads=self.threads)
            if linearize:
                options.update(linearize=True, execution_mode="dense")
            if self._gravity:
                options.update(pressure_layout=self.pressure_layout, pressure_solver=self.pressure_solver)
            self._plan = self._surface.from_floodwarp(state, **options)
        if linearize and not self._plan.settings.get("surface_hydraulic_actions"):
            raise RuntimeError("Request linearize=True when first preparing the Rust CPU worker")
        return self._plan.settings

    def execution_diagnostics(self):
        report = super().execution_diagnostics()
        report["threads"] = self.threads
        if self._gravity:
            report.update(pressure_solver=self.pressure_solver, pressure_layout=self.pressure_layout)
        if self._plan is not None:
            report.update(self._plan.metrics())
            if self._plan.settings.get("surface_hydraulic_actions"):
                report.update(linearize=True, execution="dense")
        return report
