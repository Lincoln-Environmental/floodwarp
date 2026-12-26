# FloodWarp manual

Start with [installation and the CPU check](quickstart.md). To run a local
model, use the [UI guide](UI.md) and [spatial inputs guide](UI_SPATIAL.md).
For Python, see the [runnable examples](examples/), [direct inputs](INPUTS.md),
[Hancock structures](HANCOCK_STRUCTURES.md) and [FV1 culverts](FV1_STRUCTURES.md).

## Searchable HTML and API reference

Download **floodwarp-manual** from a successful [main build](https://github.com/Lincoln-Environmental/floodwarp/actions/workflows/cpu-smoke.yml?query=branch%3Amain)
and open `index.html` after extracting it. Alternatively, build the manual
from a checkout or extracted source distribution on Python 3.14.

```bash
python -m pip install '.[docs]'
python -m sphinx -n -W --keep-going -b html docs docs/_build/html
```

Open `docs/_build/html/index.html`. Sphinx reads signatures from the
installed package. Reinstall after editing the code or use an editable
installation while developing.

See the [release notes](RELEASE_NOTES_v0.3.0.md), [development guide](DEVELOPMENT.md)
and [historical benchmarks](https://github.com/Lincoln-Environmental/floodwarp/blob/main/BENCHMARKS.md) for background.
