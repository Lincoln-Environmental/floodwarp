# SPDX-License-Identifier: AGPL-3.0-only
"""CPU binding for the shared resident Hancock plan and checkpoint contract."""
import operator

import numpy as np

# This adapter handles model validation, rebinds, sparse observations and
# durable restart on the host. Only prepare() selects an executable.
from .vulkan_hancock import VulkanHancock


class RustHancock(VulkanHancock):
    """Run complete structured Hancock intervals in the CPU-only Rust worker."""

    backend = "rust_cpu"
    _supports_structures = True
    _gravity_modes = ("dense", "compact", "auto")

    def __init__(self, *, threads=4, device, pressure_layout="auto", pressure_solver="pcg",
                 execution_mode="auto", track_hazard=False, **options):
        try:
            from gpu_execution.surface_cpu import CpuSurface
        except ImportError as exc:
            raise ImportError("Install the GPU Execution CPU wheel alongside FloodWarp") from exc
        if not isinstance(track_hazard, bool):
            raise ValueError("track_hazard must be boolean")
        self.track_hazard = track_hazard
        self.threads = threads
        if pressure_layout not in ("auto", "dense", "packed") or pressure_solver not in ("pcg", "chebyshev"):
            raise ValueError("Invalid pressure layout or solver")
        if options.get("implicit_gravity") and not hasattr(CpuSurface, "pressure_system"):
            raise RuntimeError("Update GPU Execution to the CPU release with gravity projection")
        self.pressure_layout = pressure_layout
        self.pressure_solver = pressure_solver
        if options.get("structures") and not getattr(CpuSurface, "supports_structures", False):
            raise RuntimeError("Update GPU Execution for native hydraulic structures")
        routed = options.pop("routed_contact_infiltration", False)
        if not isinstance(routed, bool):
            raise ValueError("routed_contact_infiltration must be boolean")
        if routed and not getattr(CpuSurface, "supports_routed_contact", False):
            raise RuntimeError("Update GPU Execution for routed contact losses")
        if options.get("compact_step") is False:
            raise NotImplementedError("Rust CPU requires the compact Hancock step")
        options.setdefault("compact_step", True)
        super().__init__(device=device, execution_mode=execution_mode, **options)
        self._routed_contact_infiltration = routed
        self.device = "rust:cpu"
        self._surface = CpuSurface
        if self.track_hazard:
            import warp as wp
            if not hasattr(CpuSurface, "track_hazard"):
                raise RuntimeError("Update GPU Execution for accepted endpoint diagnostics")
            for key in ("maximum_speed", "maximum_unit_discharge"):
                self._fields[key] = wp.zeros_like(self._fields["maximum"])

    def _validate_native_scheme(self):
        if self._mixed_flux or self._mixed_predictor:
            raise NotImplementedError("Rust CPU requires FP64 prediction and fluxes")
        if (self.flux_scheme != "contact_hll" or self.free_boundary_reconstruction != "one_sided"
                or self.stage_boundary_momentum != "velocity_extrapolation"):
            from gpu_execution.surface_cpu import CpuSurface
            if not getattr(CpuSurface, "supports_face_options", False):
                raise RuntimeError("Update GPU Execution for the selected Hancock boundary or flux scheme")

    def _network(self):
        """Translate validated FloodWarp definitions into native rows once."""
        links = np.empty((0, 16))
        pumps = np.empty((0, 12))
        points = np.empty((0, 2))
        if self._structures is not None:
            model = self._structures
            ends = model.cells.numpy()[model.ends.numpy()]
            opening = model.openings.numpy()
            names = ("kind", "width", "height", "invert_a", "invert_b", "length", "manning",
                     "entrance", "exit_loss", "crest", "crest_length", "weir_factor", "one_way", "capacity")
            links = np.column_stack((ends, *[opening[name] for name in names]))
        if self._pumps is not None:
            definitions = self._pumps.definitions.numpy()
            names = ("inlet", "outlet", "inlet_area", "outlet_area", "tail", "start", "stop",
                     "shutoff", "capacity", "full", "first", "last")
            pumps = np.column_stack([definitions[name] for name in names])
            points = self._pumps.points.numpy()
        return links, pumps, points

    def _read_structures(self):
        if self._plan is None or (self._structures is None and self._pumps is None):
            return
        links, pumps, enabled = self._plan.structure_records()
        if self._structures is not None:
            self._structures.records.assign(links)
        if self._pumps is not None:
            self._pumps.records.assign(pumps)
            self._pumps.enabled.assign(enabled)

    def set_pump_enabled(self, *, enabled):
        self._require_open()
        super().set_pump_enabled(enabled=enabled)
        if self._plan is not None:
            self._plan.set_pump_enabled(self._pumps.enabled.numpy())

    def restore_device_state(self, *, state):
        super().restore_device_state(state=state)
        self._read_structures()

    def _advance(self, duration, max_steps, single, record_clock=False, schedule=None):
        result = super()._advance(duration, max_steps, single, record_clock, schedule)
        self._read_structures()
        if self._pumps is not None:
            exported = self._pumps.records.numpy()[self._pumps.external, 1]
            self._ledger["pump_outflow"] = float(exported.sum())
        return result

    def _download(self):
        super()._download()
        self._read_structures()
        if self.track_hazard:
            for key, array in self._plan.get_hazard().items():
                self._fields[key].numpy()[:] = array.ravel()

    def get_hazard(self):
        """Return peak water speed (m/s) and peak depth times speed (m²/s)."""
        if not self.track_hazard:
            raise RuntimeError("Set track_hazard=True when creating the model")
        self.prepare()
        return self._plan.get_hazard()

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
        if linearize and self.execution_mode == "compact":
            raise ValueError("Rust hydraulic derivatives require dense Hancock")
        if linearize and self._gravity:
            capability = "supports_band_trajectory" if self._local_switching else "supports_projected_trajectory"
            if not getattr(self._surface, capability, False):
                raise RuntimeError("Update GPU Execution for CPU gravity trajectory derivatives")
        if self._plan is None:
            state = dict(configuration=self._configuration(), time=self.time, steps=self.steps,
                         initial_volume=self.initial_volume, rain_times=self._times, rain_rates=self._rates,
                         arrays={key: field.numpy() for key, field in self._fields.items()})
            options = dict(execution_mode=self.execution_mode, threads=self.threads)
            if self._structures is not None or self._pumps is not None:
                options["structures"] = self._network()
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
