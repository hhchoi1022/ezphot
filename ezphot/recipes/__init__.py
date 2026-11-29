"""
ezphot.recipes - parameterized, CLI-callable photometry workflows built on ezphot objects
(ScienceImage / ImageSet / Catalog / CatalogSet). Agent-agnostic: usable by hand, by
Claude Code skills/agents, or by bridge.

    python -m ezphot.recipes.process_images   --objname EG21 --filter m400 --ra ... --dec ...
    python -m ezphot.recipes.stack <process_images summary.csv> [--ra ... --dec ...]
    python -m ezphot.recipes.dia <process_images or stack summary.csv> [--ra ... --dec ...]
    python -m ezphot.recipes.forced_photometry <image.fits or summary.csv> --ra ... --dec ... [--calibrate reference_stars]
    python -m ezphot.recipes.target_photometry --objname EG21 --ra ... --dec ...
    python -m ezphot.recipes.qa <summary.csv>
    python -m ezphot.recipes.visualize <summary.csv> [--ra ... --dec ...]
    python -m ezphot.recipes.status [--watch 60]

Function signatures, summary columns, out= defaults, failure rows, aperture numbering and the forced catalog
format are described in RECIPES_CONTRACT.md at the repository root. NothingToDo (a ValueError) is raised when the input
leaves nothing to process.
"""
import sys
import types
from importlib import import_module

from ._common import NothingToDo

# The recipe functions are imported from their modules on first access (PEP 562), so that running one recipe does not
# import all the others. `from ezphot.recipes import process_images` etc. work as before.
_EXPORTS = {
    'process_image': 'process_images', 'process_images': 'process_images',
    'stack': 'stack', 'stack_group': 'stack',
    'dia': 'dia', 'dia_image': 'dia',
    'forced_photometry': 'forced_photometry', 'forced_image': 'forced_photometry',
    'target_photometry': 'target_photometry',
    'qa': 'qa',
    'visualize': 'visualize',
    'write_status': 'status',
}
_SUBMODULES = ('defaults', 'status', '_progress')   # were loaded by the eager imports, so reachable as attributes
__all__ = ['NothingToDo'] + list(_EXPORTS) + ['defaults', 'status']


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(import_module(f'{__name__}.{_EXPORTS[name]}'), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        return import_module(f'{__name__}.{name}')
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


class _RecipesPackage(types.ModuleType):
    """Most recipe functions share their module's name (process_images, stack, dia, ...). Importing a submodule binds it
    as an attribute of the package; with the eager imports the function then took the name, so
    ezphot.recipes.<name> was the function. Keep that: do not let a submodule take a function's name (the module stays
    in sys.modules, and `import ezphot.recipes.dia` / `python -m ezphot.recipes.dia` work as before)."""

    def __setattr__(self, name, value):
        if name in _EXPORTS and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _RecipesPackage
