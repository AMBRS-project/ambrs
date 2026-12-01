"""ambrs.scenario - types and functions supporting the creation of single
simulation scenarios.
"""

from dataclasses import dataclass
from typing import Optional

from .aerosol import AerosolModalSizeState
from .emissions import AerosolEmissions
from .gas import GasSpecies


@dataclass
class Scenario:
    """Scenario: an abstract description of an aerosol configuration, expressed
in terms of state information"""
    aerosol_state: AerosolModalSizeState  # could also be sectional, stochastic, etc
    gas_state: dict[GasSpecies, float]    # gas mole ratios [mol/mol dry air]
    flux: float
    relative_humidity: float
    temperature: float
    pressure: float
    height: float
    gas_emissions: Optional[list[tuple[float, dict], ...]] = None
    gas_background: Optional[list[tuple[float, dict], ...]] = None
    aerosol_emissions: Optional[list[AerosolEmissions]] = None
    aerosol_background: Optional[list[AerosolEmissions]] = None
