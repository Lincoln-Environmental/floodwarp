FloodWarp
=========

Simulate rainfall, surface flow and inundation on a grid using CPU or
NVIDIA CUDA. Start with the :doc:`installation check <quickstart>`, then
choose a workflow.

* **Work with arrays.** :doc:`Route a storm down a slope <tutorial>`,
  track where the rain goes and resume a saved model.
* **Work with maps.** :doc:`Run the local interface <UI>` with the bundled
  terrain or supply your own elevation grid, rainfall and boundary conditions.
* **Automate a study.** Use the :doc:`Python API <api>` to prepare inputs,
  run a model and export water depths and time series.

The default solver is adaptive MUSCL–Hancock. Compare assumptions and
select a formulation in :doc:`INPUTS`. The examples demonstrate software
behaviour. For a site assessment, check terrain, boundary conditions,
rainfall, losses and predictions against local observations.

.. toctree::
   :caption: Getting started
   :maxdepth: 2

   quickstart
   tutorial
   UI
   UI_SPATIAL

.. toctree::
   :caption: Modelling reference
   :maxdepth: 2

   api
   INPUTS
   HANCOCK_STRUCTURES
   FV1_STRUCTURES
   RUN_METRICS

.. toctree::
   :caption: Project
   :maxdepth: 1

   RELEASE_NOTES_v0.3.0
   Validation records <https://github.com/Lincoln-Environmental/floodwarp/tree/main/validation>
   Responsible use <https://github.com/Lincoln-Environmental/floodwarp/blob/main/DISCLAIMER.md>
   Source code <https://github.com/Lincoln-Environmental/floodwarp>

Developed by Patrick Durney. Copyright Lincoln Agritech Ltd.
Software licensed under AGPL-3.0-only.
See the `scientific and data credits <https://github.com/Lincoln-Environmental/floodwarp/blob/main/THIRD_PARTY_NOTICES.md>`_.
