"""ambrs.ppe - types and functions supporting the creation of perturbed-parameter
ensembles (PPE).

We use frozen scipy.stats distributions (specifically the rv_continuous ones)
for sampling. These frozen distributions fix the shape parameters, location, and
scale factors for each random variable.
"""

from collections.abc import Iterable
import numpy as np
import pyDOE
import scipy.stats
import itertools # for cartesian products of parameter sweeps

from dataclasses import dataclass
from math import log10, pow
from typing import Optional
from .aerosol import \
    AerosolModalSizeState, AerosolModeState, AerosolModePopulation, \
    AerosolModalSizeDistribution, AerosolModalSizePopulation, AerosolSpecies, \
    RVFrozenDistribution, Delta
from .gas import GasSpecies, GasMixture
from .scenario import Scenario
from .emissions import AerosolEmissions

@dataclass(frozen=True)
class EnsembleSpecification:
    """EnsembleSpecification: a set of distributions from which members of a
PPE are sampled"""
    name: str
    initial_aerosol: AerosolModalSizeDistribution
    gas_state: dict[GasSpecies, RVFrozenDistribution]
    flux: RVFrozenDistribution
    relative_humidity: RVFrozenDistribution
    temperature: RVFrozenDistribution
    pressure: RVFrozenDistribution
    height: float
    # TODO: I'm not sure gas_emissions and gas_background work yet
    gas_emissions: Optional[list[tuple[float, dict[GasSpecies, float]]]] = None
    gas_background: Optional[list[tuple[float, dict[GasSpecies, float]]]] = None
    # TODO: Aerosol emissions and background work only for PartMC right now
    aerosol_emissions: Optional[list[AerosolEmissions]] = None
    aerosol_background: Optional[list[AerosolEmissions]] = None

    def __init__(
        self,
        name: str,
        aerosol_state: AerosolModalSizeDistribution,
        gas_state: dict[GasSpecies, RVFrozenDistribution],
        flux: RVFrozenDistribution,
        relative_humidity: RVFrozenDistribution,
        temperature: RVFrozenDistribution,
        pressure: RVFrozenDistribution,
        height: float,
        gas_emissions: Optional[list[tuple[float, dict[GasSpecies, RVFrozenDistribution]]]] = None,
        gas_background: Optional[list[tuple[float, dict[GasSpecies, RVFrozenDistribution]]]] = None,
        aerosol_emissions: Optional[list[AerosolEmissions]] = None,
        aerosol_background: Optional[list[AerosolEmissions]] = None
    ):
        object.__setattr__(self,'name',name)
        object.__setattr__(self,'aerosol_state',aerosol_state)
        object.__setattr__(self,'gas_state',
            {
                species: (
                    mixing_ratio
                    if callable(getattr(mixing_ratio,'ppf',None))
                    else Delta(mixing_ratio)
                )
                for species, mixing_ratio in gas_state.items()
            })
        if callable(getattr(flux,'ppf',None)):
            object.__setattr__(self,'flux',flux)
        elif isinstance(flux,(int,float)):
            object.__setattr__(self,'flux',Delta(flux))
        if callable(getattr(relative_humidity,'ppf',None)):
            object.__setattr__(self,'relative_humidity',relative_humidity)
        elif isinstance(relative_humidity,(int,float)):
            object.__setattr__(self,'relative_humidity',Delta(relative_humidity))
        if callable(getattr(temperature,'ppf',None)):
            object.__setattr__(self,'temperature',temperature)
        elif isinstance(temperature,(int,float)):
            object.__setattr__(self,'temperature',Delta(temperature))
        if callable(getattr(pressure,'ppf',None)):
            object.__setattr__(self,'pressure',pressure)
        elif isinstance(pressure,(int,float)):
            object.__setattr__(self,'pressure',Delta(pressure))
        object.__setattr__(self,'height',height)
        object.__setattr__(self,'gas_emissions',gas_emissions)
        object.__setattr__(self,'gas_background',gas_background)
        object.__setattr__(self,'aerosol_emissions',aerosol_emissions)
        object.__setattr__(self,'aerosol_background',aerosol_background)

@dataclass(frozen=True)
class Ensemble:
    """Ensemble: an ensemble defined by values sampled from the distributions of
a specific EnsembleSpecification"""
    aerosol_state: AerosolModalSizePopulation
    gas_state: dict[GasSpecies, np.array]
    flux: np.array
    relative_humidity: np.array
    temperature: np.array
    pressure: np.array
    height: float
    gas_emissions: Optional[list[tuple[float, dict[GasSpecies, np.ndarray]]]] = None
    gas_background: Optional[list[tuple[float, dict[GasSpecies, np.ndarray]]]] = None
    aerosol_emissions: Optional[list[AerosolEmissions]] = None
    aerosol_background: Optional[list[AerosolEmissions]] = None
    specification: Optional[EnsembleSpecification] = None # if used for creation

    def __len__(self):
        return len(self.aerosol_state)

    def __iter__(self):
        for i in range(len(self)):
            yield self.member(i)

    def member(self, i: int) -> Scenario:
        """ensemble.member(i) -> extracts Scenario from ith ensemble member"""
        return Scenario(
            aerosol_state = self.aerosol_state.member(i),
            gas_state = {
                species: mixing_ratio[i]
                for species, mixing_ratio in self.gas_state.items()
            },
            flux = self.flux[i],
            relative_humidity = self.relative_humidity[i],
            temperature = self.temperature[i],
            pressure = self.pressure[i] if isinstance(self.pressure, Iterable) else self.pressure,
            height = self.height,
            gas_emissions = self.gas_emissions,
            gas_background = self.gas_background,
            aerosol_emissions = self.aerosol_emissions,
            aerosol_background = self.aerosol_background,
        )

#------------------------------------------------
# Ensembles constructed by aggregating scenarios
#------------------------------------------------

def ensemble_from_scenarios(scenarios: list[Scenario]):
    """ensemble_from_scenarios(scenarios) -> ensemble consisting of exactly the
specified scenarios (which must all have the same particle size representation)"""
    n = len(scenarios)
    if n == 0:
        raise ValueError("No scenarios provided for ensemble!")

    # assemble size-independent data
    flux = np.array([scenario.flux for scenario in scenarios])
    relative_humidity = np.array([scenario.relative_humidity for scenario in scenarios])
    temperature = np.array([scenario.temperature for scenario in scenarios])
    pressure = np.array([scenario.pressure for scenario in scenarios])
    # handle particle size data
    size = None
    if isinstance(scenarios[0].aerosol_state, AerosolModalSizeState):
        modes=[]
        for m, mode in enumerate(scenarios[0].aerosol_state.modes):
            species = mode.mass_fractions.keys()
            modes.append(AerosolModePopulation(
                name = mode.name,
                number = np.array([scenario.aerosol_state.modes[m].number \
                                   for scenario in scenarios]),
                geom_mean_diam = np.array([scenario.aerosol_state.modes[m].geom_mean_diam \
                                           for scenario in scenarios]),
                log10_geom_std_dev = np.array([scenario.aerosol_state.modes[m].log10_geom_std_dev \
                                              for scenario in scenarios]),
                mass_fractions = {
                    s: np.array([
                        scenario.aerosol_state.modes[m].mass_fractions[s]
                        for scenario in scenarios
                    ])
                    for s in species
                },
            ))
        size = AerosolModalSizePopulation(
            modes = tuple(modes),
        )
    else:
        raise TypeError("Invalid particle size information in scenarios!")
    gas_state = {
        species: np.array([
            scenario.gas_state[species]
            for scenario in scenarios
        ])
        for species in scenarios[0].gas_state
    }
    return Ensemble(
        aerosol_state = size,
        gas_state = gas_state,
        flux = flux,
        relative_humidity = relative_humidity,
        temperature = temperature,
        pressure = pressure,
        height = scenarios[0].height,
        gas_emissions = scenarios[0].gas_emissions,
        gas_background = scenarios[0].gas_background,
        aerosol_emissions = scenarios[0].aerosol_emissions,
        aerosol_background = scenarios[0].aerosol_background,
    )

#-------------------------------------------------
# Ensembles constructed by sampling distributions
#-------------------------------------------------

def sample(specification: EnsembleSpecification, n: int) -> Ensemble:
    """sample(spec, n) -> n-member ensemble sampled from a specification"""
    size = None
    if isinstance(specification.aerosol_state, AerosolModalSizeDistribution):
        size = AerosolModalSizePopulation(
            modes=tuple([
                AerosolModePopulation(
                    name = mode.name,
                    number = mode.number.rvs(n),
                    geom_mean_diam = mode.geom_mean_diam.rvs(n),
                    log10_geom_std_dev = mode.log10_geom_std_dev.rvs(n),
                    mass_fractions = {
                        species: mass_fraction.rvs(n)
                        for species, mass_fraction in mode.mass_fractions.items()
                    },
                ) for mode in specification.aerosol_state.modes]),
        )
        # normalize mass fractions
        for mode in size.modes:
            factor = sum([
                mass_fraction
                for _, mass_fraction in mode.mass_fractions.items()
            ])
            mode.mass_fractions = {
                species: mass_fraction/factor
                for species, mass_fraction in mode.mass_fractions.items()
            }
    return Ensemble(
        specification = specification,
        aerosol_state = size,
        gas_state = {
            species: mixing_ratio.rvs(n)
            for species, mixing_ratio in specification.gas_state.items()
        },
        flux = specification.flux.rvs(n),
        relative_humidity = specification.relative_humidity.rvs(n),
        temperature = specification.temperature.rvs(n),
        pressure = specification.pressure.rvs(n),
        height = specification.height,
        gas_emissions = specification.gas_emissions,
        gas_background = specification.gas_background,
        aerosol_emissions = specification.aerosol_emissions,
        aerosol_background = specification.aerosol_background,
    )

def lhs(specification: EnsembleSpecification,
        n: int,
        criterion = None,
        iterations = None,
        seed: Optional[int] = None) -> Ensemble:
    """lhs(specification, n, [criterion, iterations, seed]) -> n-member ensemble
generated from latin hypercube sampling applied to the given specification. The
optional arguments are passed along to pyDOE's lhs function, which creates the
distribution from which ensemble members are sampled. If seed is provided, the
Latin hypercube design is reproducible."""
    num_gases = len(specification.gas_state)
    n_factors = num_gases + 4 # size-independent factors: num_gases + flux + relative_humidity + temperature (!!!FIXME) + presssure
    lhd = None # latin hypercube distribution (created depending on particle
               # size representation)
    size = None
    if isinstance(specification.aerosol_state, AerosolModalSizeDistribution):
        # count up mode-related factors
        for mode in specification.aerosol_state.modes:
            n_factors += 3 + len(mode.mass_fractions) # !!!FIXME Changed offset to 3 from 2 throughout to accommodate sigmag dist
        # lhd is a 2D array with indices (sample index, factor index)
        if seed is None:
            lhd = pyDOE.lhs(n_factors, n, criterion, iterations)
        else:
            rng_state = np.random.get_state()
            try:
                np.random.seed(seed)
                lhd = pyDOE.lhs(n_factors, n, criterion, iterations)
            finally:
                np.random.set_state(rng_state)
        num_species = [len(mode.mass_fractions) for mode in specification.aerosol_state.modes]
        size = AerosolModalSizePopulation(
            modes=tuple([
                AerosolModePopulation(
                    name = mode.name,
                    number=mode.number.ppf(lhd[:,(3+num_species[m])*m]),
                    geom_mean_diam=mode.geom_mean_diam.ppf(lhd[:,(3+num_species[m])*m+1]),
                    log10_geom_std_dev=np.array(mode.log10_geom_std_dev.ppf(lhd[:,(3+num_species[m])*m+2])),
                    mass_fractions={
                        species: mass_fraction.ppf(lhd[:,(3+num_species[m])*m+3+f])
                        for f, (species, mass_fraction) in enumerate(mode.mass_fractions.items())
                    },
                ) for m, mode in enumerate(specification.aerosol_state.modes)]),
        )

        # FIXME: laura's janky fix to set some mass fractions to zero
        for mode in size.modes:
            for mass_fraction in mode.mass_fractions.values():
                mass_fraction[np.isnan(mass_fraction)] = 0.0
        
        # FIXME: laura's janky fix to normalize mass fractions
        for mode in size.modes:
            factor = sum([mass_fraction for mass_fraction in mode.mass_fractions.values()])
            mode.mass_fractions = {
                species: mass_fraction/factor
                for species, mass_fraction in mode.mass_fractions.items()
            }

    gas_state = {
        species: mixing_ratio.ppf(lhd[:,-4-(num_gases-i)])
        for i, (species, mixing_ratio) in enumerate(specification.gas_state.items())
    }
    return Ensemble(
        specification = specification,
        aerosol_state = size,
        gas_state = gas_state,
        flux = specification.flux.ppf(lhd[:,-4]), # !!!FIXME Following indices shifted down by 1 to accommodate pressure
        relative_humidity = specification.relative_humidity.ppf(lhd[:,-3]),
        temperature = specification.temperature.ppf(lhd[:,-2]),
        pressure = specification.pressure.ppf(lhd[:,-1]),
        height = specification.height,
        gas_emissions = specification.gas_emissions,
        gas_background = specification.gas_background,
    )

#---------------------------
# Swept-parameter ensembles
#---------------------------

@dataclass(frozen=True)
class LinearParameterSweep:
    """LinearParameterSweep(a, b, n) - an n-step, uniformly-spaced sweep in the
parameter range [a, b]"""
    a: float
    b: float
    n: int

    def __len__(self) -> int: # `len(sweep)` returns number of values swept
        return self.n

    def __iter__(self) -> float: # `for p in sweep` allows iteration over assumed values
        assert(self.b - self.a > 0)
        step = (self.b - self.a)/self.n
        for i in range(self.n):
            yield self.a + i*step

@dataclass(frozen=True)
class LogarithmicParameterSweep:
    """LogarithmicParameterSweep(a, b, n) - an n-step, log10-spaced sweep in the
parameter range [a, b]"""
    a: float
    b: float
    n: int

    def __len__(self) -> int: # returns number of values swept
        return self.n

    def __iter__(self) -> float: # allows iteration over assumed values
        assert(self.b - self.a > 0)
        log_a = log10(self.a)
        log_b = log10(self.b)
        step = (log_b - log_a)/self.n
        for i in range(self.n):
            yield pow(10, log_a + i*step)

@dataclass(frozen=True)
class AerosolModeParameterSweeps:
    """AerosolModeParameterSweep: a set of parameter sweep ranges for a single,
internally-mixed aerosol mode"""
    number: Optional[LinearParameterSweep | LogarithmicParameterSweep] = None
    geom_mean_diam: Optional[LinearParameterSweep | LogarithmicParameterSweep] = None
    mass_fractions: Optional[dict[AerosolSpecies, LinearParameterSweep | LogarithmicParameterSweep]] = None

@dataclass(frozen=True)
class AerosolModalSizeParameterSweeps:
    """AerosolModalSizeParameterSweeps: a set of parameter sweep ranges for
modal aerosol particle size"""
    modes: Optional[tuple[Optional[AerosolModeParameterSweeps], ...]] = None

@dataclass(frozen=True)
class AerosolParameterSweeps:
    """AerosolParameterSweeps: a set of aerosol parameter "sweep" ranges used by
the sweep function to construct an ensemble from a reference state.

Each sweep range is ultimately specified by one of the following:
* LinearParameterSweep(a, b, step) - a uniformly-spaced sweep in the parameter
  range [a, b]
* LogarithmicParameterSweep(a, b, step) - a logarithmically-spaced sweep in
  the parameter range [a, b]

If no sweep is specified for a given parameter, that parameter assumes a
value specified by the reference_state passed to the sweep function.
"""
    aerosol_state: Optional[AerosolModalSizeParameterSweeps] = None
    gas_state: Optional[dict[GasSpecies, LinearParameterSweep | LogarithmicParameterSweep]] = None
    flux: Optional[LinearParameterSweep | LogarithmicParameterSweep] = None
    relative_humidity: Optional[LinearParameterSweep | LogarithmicParameterSweep] = None
    temperature: Optional[LinearParameterSweep | LogarithmicParameterSweep] = None

def modal_size_factors(ref_size: AerosolModalSizeState,
                       sweeps: AerosolModalSizeParameterSweeps) -> list:
    """Returns a list of numpy arrays containing all values assumed by
modal parameter sweeps for every mode in a modal particle size description.
These arrays represent "factors" in the cartesian product representing all
possible combinations of parameters."""
    factors = []
    for m, mode in enumerate(ref_size.modes):
        if sweeps and sweeps.modes and sweeps.modes[m] and sweeps.modes[m].number:
            numbers = [n for n in sweeps.modes[m].number]
        else:
            numbers = [ref_size.modes[m].number]
        factors.append(numbers)
        if sweeps and sweeps.modes and sweeps.modes[m] and sweeps.modes[m].geom_mean_diam:
            diameters = [d for d in sweeps.modes[m].geom_mean_diam]
        else:
            diameters = [ref_size.modes[m].geom_mean_diam]
        factors.append(diameters)
        if sweeps and sweeps.modes and sweeps.modes[m] and sweeps.modes[m].mass_fractions:
            for mf in sweeps.modes[m].mass_fractions.values():
                mass_fracs = [f for f in mf]
                factors.append(mass_fracs)
        else:
            for mf in ref_size.modes[m].mass_fractions.values():
                factors.append([mf])
    return factors

def sweep(reference_state: Scenario, sweeps: AerosolParameterSweeps) -> Ensemble:
    """sweep(reference_state, sweeps) -> ensemble generated by initializing a
"reference state" and performing sweeps for the parameters specified in the
given ParameterSweep. The size of the ensemble is determined by the specified
parameter sweeps"""
    # We form a cartesian product of all parameter sweeps ("factors") to obtain
    # the set of all possible parameter combinations.
    if isinstance(reference_state.aerosol_state, AerosolModalSizeState): # modal
        if sweeps and sweeps.aerosol_state and not isinstance(sweeps.aerosol_state, AerosolModalSizeParameterSweeps):
            raise TypeError('sweep: Reference state and sweeps have mismatched particle size representations!')
        else:
            factors = modal_size_factors(reference_state.aerosol_state, sweeps.aerosol_state)
    else:
        raise TypeError(f'sweep: Unsupported particle size representation: {reference_state.aerosol_state.__class__}')
    if sweeps.gas_state:
        for gas_state in sweeps.gas_state.values():
            factors.append([c for c in gas_state])
    else:
        for c in reference_state.gas_state:
            factors.append([reference_state.gas_state[c]])
    if sweeps.flux:
        factors.append([F for F in sweeps.flux])
    else:
        factors.append([reference_state.flux])
    if sweeps.relative_humidity:
        factors.append([rh for rh in sweeps.relative_humidity])
    else:
        factors.append([reference_state.relative_humidity])
    if sweeps.temperature:
        factors.append([T for T in sweeps.temperature])
    else:
        factors.append([reference_state.temperature])

    # form all parameter combinations to populate an ensemble
    all_params = list(itertools.product(*factors))
    members = []
    for params in all_params:
        index = 0
        aerosol_state = None
        if isinstance(reference_state.aerosol_state, AerosolModalSizeState):
            mode_states = []
            for mode in reference_state.aerosol_state.modes:
                num_species = len(mode.mass_fractions)
                mass_fractions = {
                    species: params[index+2+i]
                    for i, species in enumerate(mode.mass_fractions)
                }
                mode_states.append(
                    AerosolModeState(
                        name = mode.name,
                        number = params[index],
                        geom_mean_diam = params[index+1],
                        log10_geom_std_dev = mode.log10_geom_std_dev,
                        mass_fractions = mass_fractions,
                    ),
                )
                index += 2 + num_species
            aerosol_state = AerosolModalSizeState(
                modes = mode_states,
            )
        else:
            raise TypeError(f'Unsupported particle size state: {reference_state.aerosol_state.__class__}')
        gas_state = {
            species: params[index+i]
            for i, species in enumerate(reference_state.gas_state)
        }
        index += len(gas_state)
        member = Scenario(
            aerosol_state = aerosol_state,
            gas_state = gas_state,
            flux = params[index],
            relative_humidity = params[index + 1],
            temperature = params[index + 2],
            pressure = reference_state.pressure,
            height = reference_state.height,
            gas_emissions = reference_state.gas_emissions,
            gas_background = reference_state.gas_background,
            aerosol_emissions = reference_state.aerosol_emissions,
            aerosol_background = reference_state.aerosol_background,
        )
        index += 3
        members.append(member)

    return ensemble_from_scenarios(members)
