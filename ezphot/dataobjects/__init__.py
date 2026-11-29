from .catalog import Catalog
from .catalogset import CatalogSet

# PhotometricSpectrum, LightCurve and Spectrum pull in plotting and spectral packages (specutils, pyphot, ...):
# imported on first access (PEP 562); `from ezphot.dataobjects import Spectrum` works as before.
_LAZY = {'PhotometricSpectrum': 'photometricspectrum', 'LightCurve': 'lightcurve', 'Spectrum': 'spectrum'}
__all__ = ['Catalog', 'CatalogSet', 'PhotometricSpectrum', 'LightCurve', 'Spectrum',
           'catalog', 'catalogset', 'photometricspectrum', 'lightcurve', 'spectrum']


def __getattr__(name):
    from importlib import import_module
    if name in _LAZY:
        value = getattr(import_module(f'{__name__}.{_LAZY[name]}'), name)
        globals()[name] = value
        return value
    if name in _LAZY.values():   # the submodule itself (ezphot.dataobjects.spectrum), loaded before as well
        return import_module(f'{__name__}.{name}')
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
