"""Physical constants"""

from dataclasses import dataclass

@dataclass
class MolarMass:
    """Various molar masses (kg mol-1)"""
    DRY_AIR: float
    H2SO4: float
    NH4: float
    SO2: float
    SO4: float
    SOAG: float

MOLAR_MASS = MolarMass(
    DRY_AIR=0.02897,
    H2SO4=0.098079,
    NH4=0.018,
    SO2=0.06407,
    SO4=0.096,
    SOAG=0.25,
)
