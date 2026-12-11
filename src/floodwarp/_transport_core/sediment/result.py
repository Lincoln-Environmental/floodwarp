"""Portable suspended-sediment fields and their complete mass accounts."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from ..transport.result import TransportResult


@dataclass
class SedimentResult(TransportResult):
    """Selected suspended and bed snapshots; the budget includes both phases.

    :param name: Sediment class identifier.
    :param snapshots: Physical cell arrays, including suspended/bed mass in kg.
    :param cumulative_erosion: Gross internal bed-to-suspension transfer, kg.
    :param cumulative_deposition: Gross internal suspension-to-bed transfer, kg.
    """

    name: str = "sediment"
    snapshots: list[dict[str, np.ndarray]] = field(default_factory=list)
    cumulative_erosion: float = 0.0
    cumulative_deposition: float = 0.0

    def write_npz(self, path: str | Path) -> Path:
        """Save requested concentrations, suspended/bed masses and transfer fields.

        :param path: Result archive destination; this is not a restart file.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fields = {
            key: np.stack([snapshot[key] for snapshot in self.snapshots])
            for key in (
                "water_volume",
                "suspended_mass",
                "bed_mass",
                "bed_inventory",
                "eroded_mass",
                "deposited_mass",
            )
        }
        with destination.open("wb") as stream:
            np.savez_compressed(
                stream,
                times=self.times,
                concentrations=np.stack(self.states),
                step_times=self.step_times,
                mass_history=self.mass_history,
                observation_history=self.observation_history,
                observation_indices=self.observation_indices,
                accepted_steps=np.int64(self.accepted_steps),
                rejected_steps=np.int64(self.rejected_steps),
                **fields,
            )
        return destination

    def write_budget_json(self, path: str | Path) -> Path:
        """Save complete external and internal sediment transfer accounts.

        :param path: Destination JSON filename.
        """
        destination = super().write_budget_json(path)
        payload = json.loads(destination.read_text(encoding="utf-8"))
        payload.update(
            sediment_class=self.name,
            inventory_convention="suspended plus finite bed mass, kg; fixed bed geometry",
            erosion_law="M * max(bed_shear/critical_shear - 1, 0), finite-stock limited",
            deposition_law="settling_velocity * near_bed_factor * suspended_concentration",
            dry_cell_rule="suspended residue deposits; rewetting alone does not resuspend",
            cumulative_erosion=self.cumulative_erosion,
            cumulative_deposition=self.cumulative_deposition,
            suspended_mass_final=float(np.sum(self.snapshots[-1]["suspended_mass"])),
            bed_mass_final=float(np.sum(self.snapshots[-1]["bed_mass"])),
        )
        destination.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return destination
