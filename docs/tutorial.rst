Route a storm and read the results
==================================

A sloping grid
--------------

Save :download:`storm.py <examples/storm.py>` and run ``python storm.py``
in the environment from :doc:`quickstart`. The script needs only the core
package. It uses the default adaptive MUSCL–Hancock solver.

The 12 × 16 cells cover 4,800 m². The bed falls 1 cm per metre towards
the east. The east edge drains freely and the other edges are closed.
Rain peaks after five minutes, stops after ten and is followed by five
minutes of drainage. There is no infiltration in this example.

.. literalinclude:: examples/storm.py
   :language: python

Read the balance
----------------

The triangular storm deposits 6 mm over the grid, a total of 28.8 m³.
These are rounded values for the three output times on CPU.

.. list-table::
   :header-rows: 1

   * - Time (s)
     - Rain (m³)
     - Outflow (m³)
     - Storage (m³)
   * - 300
     - 14.400
     - 2.933
     - 11.467
   * - 600
     - 28.800
     - 16.091
     - 12.709
   * - 900
     - 28.800
     - 26.545
     - 2.255

Rain and outflow accumulate from the start of the run. Storage describes
the water present at each instant. Between 600 and 900 seconds, rain
stays fixed and the increase in outflow matches the loss of storage.
The balance residual should stay near zero. To compute average discharge
over an interval, divide the change in outflow by the elapsed seconds.

To retain a depth snapshot, call ``model.solver.get_water_depth().copy()``
at the sampling time. A CPU array can share memory with the model.
Row zero is the southern edge. Sum simultaneous active-cell depths times
cell area to recover storage. A map of maximum depths combines peaks
from different times and cannot give a simultaneous water volume.

Save and resume
---------------

Save :download:`restart.py <examples/restart.py>` beside ``storm.py``.
From that directory, run ``python restart.py``.
It creates or replaces ``storm-600.npz``. The second model must have the
same forcing, grid, hydraulic settings and boundary faces as the first.

.. literalinclude:: examples/restart.py
   :language: python

The final time is **900 seconds**. The target passed to
:py:func:`~floodwarp.model.advance` is absolute. A checkpoint with a
different input identity or incompatible numerical revision is rejected.
Keep the original script and input files with your checkpoint.

Use a GeoTIFF and rainfall CSV
------------------------------

Install the ``ui`` extra. Download :download:`run_raster.py <examples/run_raster.py>`
into a new working directory. Run these commands there.

.. code-block:: bash

   python -m floodwarp.ui_example
   python run_raster.py

The first command copies a tiny terrain, mask and rainfall series to
``floodwarp-example``. It refuses to overwrite an existing directory.
The second runs the raster workflow without starting a web server.

.. literalinclude:: examples/run_raster.py
   :language: python

Read the final row of ``water_balance.csv`` in the new output directory.
At 120 s the bundled example has received 1.23 m³ of rain. Compare
``final_depth.tif`` with ``maximum_depth.tif``. The GeoTIFFs preserve
the input grid and mask. ``run_config.json`` records the resolved settings.

To use your own data, set the paths and vertical datum in the script.
Supply a north-up projected terrain in metres and a matching domain mask,
or set ``domain_mode="all"`` to use every valid elevation cell. The
default CSV header is ``time_h,rainfall_mm_h``. Start at hour zero, end
with zero intensity and set the run duration in seconds to cover the
full event. See :doc:`UI_SPATIAL` for spatial roughness, soil and stage
inputs and :doc:`INPUTS` for the direct array conventions.
