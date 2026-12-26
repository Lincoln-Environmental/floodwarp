Python API
==========

Use the direct model interface for arrays and the raster runner for a complete
on-disk run. Keyword arguments make units and face orientation explicit.
See :doc:`tutorial` for complete scripts and :doc:`INPUTS` for solver options.

Terrain and boundaries
----------------------

.. currentmodule:: floodwarp.inputs

.. autoclass:: Terrain

.. autofunction:: terrain_from_array

.. autofunction:: with_active_mask

.. autofunction:: boundary_faces

Raster I/O
----------

The following functions require the ``raster`` or ``ui`` extra.
Pass file paths as ``pathlib.Path`` objects.

.. autofunction:: read_terrain

.. autofunction:: read_aligned_field

.. autofunction:: read_active_mask

.. autofunction:: write_raster

Simulation and diagnostics
--------------------------

.. currentmodule:: floodwarp.model

.. autoclass:: Model

.. autofunction:: create_model

.. autofunction:: advance

.. autofunction:: model_time

.. autofunction:: diagnostics

Restarts
--------

.. autofunction:: save_checkpoint

.. autofunction:: load_checkpoint

.. autofunction:: create_model_from_config

Raster runs
-----------

Install the ``ui`` extra to execute runs and export their products.
The same runner powers the :doc:`local interface <UI>`.

.. currentmodule:: floodwarp.ui_runner

.. autoclass:: RunConfig

.. autofunction:: prepare_run

.. autofunction:: create_run_model

.. autofunction:: create_run_directory

.. autofunction:: execute_run
