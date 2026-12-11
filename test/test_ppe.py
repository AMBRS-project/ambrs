# unit tests for the ambrs.ppe package

import ambrs.aerosol as aerosol
import ambrs.gas as gas
import ambrs.ppe as ppe
from ambrs.scenario import Scenario
from unittest import mock
from math import log10
import numpy as np
import pytest
import scipy.stats
import unittest

# relevant aerosol and gas species
so4 = aerosol.AerosolSpecies(
    name='SO4',
    molar_mass = 97.071,
    density = 1770,
    hygroscopicity = 0.507,
)
pom = aerosol.AerosolSpecies(
    name='OC',
    molar_mass = 12.01,
    density = 1000,
    hygroscopicity = 0.5,
)
soa = aerosol.AerosolSpecies(
    name='OC',
    molar_mass = 12.01,
    density = 1000,
    hygroscopicity = 0.5,
)
bc = aerosol.AerosolSpecies(
    name='BC',
    molar_mass = 12.01,
    density = 1000,
    hygroscopicity = 0.5,
)
dst = aerosol.AerosolSpecies(
    name='OIN',
    molar_mass = 135.065,
    density = 1000,
    hygroscopicity = 0.5,
)
ncl = aerosol.AerosolSpecies(
    name='Cl',
    molar_mass = 58.44,
    density = 1000,
    hygroscopicity = 0.5,
)

so2 = gas.GasSpecies(
    name='SO2',
    molar_mass = 64.07,
)
h2so4 = gas.GasSpecies(
    name='H2SO4',
    molar_mass = 98.079,
)
#soag = gas.GasSpecies(
#    name='soag',
#    molar_mass = 12.01,
#)

# reference pressure and height
p0 = 101325 # [Pa]
h0 = 500    # [m]

class TestEnsemble(unittest.TestCase):
    """Unit tests for ambr.ppe.Ensemble"""

    def setUp(self):
        self.n = 100
        self.ref_scenario = Scenario(
            aerosols = (so4, soa, ncl),
            gases = (so2, h2so4),#, soag), FIXME: what is SOAG in MOSAIC?
            size = aerosol.AerosolModalSizeState(
                modes = (
                    aerosol.AerosolModeState(
                        name = "aitken",
                        species = [so4, soa, ncl],
                        number = 5e8,
                        geom_mean_diam = 1e-7,
                        log10_geom_std_dev = log10(1.6),
                        mass_fractions = (0.4, 0.3, 0.3),
                    ),
                ),
            ),
            gas_concs = (1e4, 1e5, 1e6),
            flux = 0.0,
            relative_humidity = 0.5,
            temperature = 298.0,
            pressure = p0,
            height = h0,
        )
        self.ensemble = ppe.Ensemble(
            aerosols = (so4, soa, ncl),
            gases = (so2, h2so4),#, soag),
            size = aerosol.AerosolModalSizePopulation(
                modes = (
                    aerosol.AerosolModePopulation(
                        name = self.ref_scenario.size.modes[0].name,
                        species = self.ref_scenario.size.modes[0].species,
                        number = np.full(self.n, self.ref_scenario.size.modes[0].number),
                        geom_mean_diam = np.full(self.n, self.ref_scenario.size.modes[0].geom_mean_diam),
                        log10_geom_std_dev = np.full(self.n, log10(1.6)),
                        mass_fractions = (
                            np.full(self.n, self.ref_scenario.size.modes[0].mass_fractions[0]),
                            np.full(self.n, self.ref_scenario.size.modes[0].mass_fractions[1]),
                            np.full(self.n, self.ref_scenario.size.modes[0].mass_fractions[2]),
                        ),
                    ),
                ),
            ),
            gas_concs = tuple([np.full(self.n, gas_conc) for gas_conc in self.ref_scenario.gas_concs]),
            flux = np.full(self.n, self.ref_scenario.flux),
            relative_humidity = np.full(self.n, self.ref_scenario.relative_humidity),
            temperature = np.full(self.n, self.ref_scenario.temperature),
            pressure = p0,
            height = h0,
        )

    def test_len(self):
        self.assertEqual(self.n, len(self.ensemble))

    def test_iteration(self):
        for scenario in self.ensemble:
            self.assertEqual(self.ref_scenario, scenario)

    def test_member(self):
        for i in range(self.n):
            self.assertEqual(self.ref_scenario, self.ensemble.member(i))

    def test_ensemble_from_scenarios(self):
        ensemble = ppe.ensemble_from_scenarios([self.ref_scenario for i in range(self.n)])
        for scenario in ensemble:
            self.assertEqual(self.ref_scenario, scenario)

class TestSampling(unittest.TestCase):
    """Unit tests for ambr.ppe sampling functions"""

    def setUp(self):
        self.n = 100
        self.ensemble_spec = ppe.EnsembleSpecification(
            name = 'mam4_ensemble',
            aerosols = (so4, pom, soa, bc, dst, ncl),
            gases = (so2, h2so4),#, soag),
            size = aerosol.AerosolModalSizeDistribution(
                modes = [
                    aerosol.AerosolModeDistribution(
                        name = "accumulation",
                        species = [so4, pom, soa, bc, dst, ncl],
                        number = scipy.stats.loguniform(3e7, 2e12),
                        geom_mean_diam = scipy.stats.loguniform(0.5e-7, 1.1e-7),
                        log10_geom_std_dev = log10(1.6),
                        mass_fractions = [
                            scipy.stats.uniform(0, 1), # so4
                            scipy.stats.uniform(0, 1), # pom
                            scipy.stats.uniform(0, 1), # soa
                            scipy.stats.uniform(0, 1), # bc
                            scipy.stats.uniform(0, 1), # dst
                            scipy.stats.uniform(0, 1), # ncl
                        ],
                    ),
                    aerosol.AerosolModeDistribution(
                        name = "aitken",
                        species = [so4, soa, ncl],
                        number = scipy.stats.loguniform(3e7, 2e12),
                        geom_mean_diam = scipy.stats.loguniform(0.5e-8, 3e-8),
                        log10_geom_std_dev = log10(1.6),
                        mass_fractions = [
                            scipy.stats.uniform(0, 1), # so4
                            scipy.stats.uniform(0, 1), # soa
                            scipy.stats.uniform(0, 1), # ncl
                        ],
                    ),
                    aerosol.AerosolModeDistribution(
                        name = "coarse",
                        species = [dst, ncl, so4, bc, pom, soa],
                        number = scipy.stats.loguniform(3e7, 2e12),
                        geom_mean_diam = scipy.stats.loguniform(1e-6, 2e-6),
                        log10_geom_std_dev = log10(1.8),
                        mass_fractions = [
                            scipy.stats.uniform(0, 1), # dst
                            scipy.stats.uniform(0, 1), # ncl
                            scipy.stats.uniform(0, 1), # so4
                            scipy.stats.uniform(0, 1), # bc
                            scipy.stats.uniform(0, 1), # pom
                            scipy.stats.uniform(0, 1), # soa
                        ],
                    ),
                    aerosol.AerosolModeDistribution(
                        name = "primary carbon",
                        species = [pom, bc],
                        number = scipy.stats.loguniform(3e7, 2e12),
                        geom_mean_diam = scipy.stats.loguniform(1e-8, 6e-8),
                        log10_geom_std_dev = log10(1.8),
                        mass_fractions = [
                            scipy.stats.uniform(0, 1), # pom
                            scipy.stats.uniform(0, 1), # bc
                        ],
                    ),
                ],
            ),
            gas_concs = tuple([scipy.stats.uniform(1e5, 1e6) for g in range(3)]),
            flux = scipy.stats.loguniform(1e-2*1e-9, 1e1*1e-9),
            relative_humidity = scipy.stats.loguniform(1e-5, 0.99),
            temperature = scipy.stats.uniform(240, 310),
            pressure = p0,
            height = h0,
        )

    def test_sample(self):
        ensemble = ppe.sample(self.ensemble_spec, self.n)
        self.assertEqual(self.n, len(ensemble))
        self.assertIsNotNone(ensemble.specification)
        for member in ensemble:
            self.assertIsInstance(member.size, aerosol.AerosolModalSizeState)
            self.assertEqual(4, len(member.size.modes))
            for mode in member.size.modes:
                self.assertTrue(mode.number >= 3e7)
                self.assertTrue(mode.number <= 2e12)
                self.assertTrue(mode.geom_mean_diam >= 0.5e-8)
                self.assertTrue(mode.geom_mean_diam <= 2e-6)
                self.assertTrue(sum(mode.mass_fractions) - 1.0 < 1e-12)

    def test_lhs(self):
        ensemble = ppe.lhs(self.ensemble_spec, self.n)
        self.assertEqual(self.n, len(ensemble))
        self.assertIsNotNone(ensemble.specification)
        for member in ensemble:
            self.assertIsInstance(member.size, aerosol.AerosolModalSizeState)
            self.assertEqual(4, len(member.size.modes))
            for mode in member.size.modes:
                self.assertTrue(mode.number >= 3e7)
                self.assertTrue(mode.number <= 2e12)
                self.assertTrue(mode.geom_mean_diam >= 0.5e-8)
                self.assertTrue(mode.geom_mean_diam <= 2e-6)
                self.assertTrue(sum(mode.mass_fractions) - 1.0 < 1e-12)

    def test_lhs_seed_reproducibility(self):
        """Same seed produces identical ensembles."""
        ensemble1 = ppe.lhs(self.ensemble_spec, self.n, seed=42)
        ensemble2 = ppe.lhs(self.ensemble_spec, self.n, seed=42)
        self.assertEqual(len(ensemble1), len(ensemble2))
        for m1, m2 in zip(ensemble1, ensemble2):
            self.assertEqual(m1.temperature, m2.temperature)
            self.assertEqual(m1.relative_humidity, m2.relative_humidity)
            self.assertEqual(m1.flux, m2.flux)
            self.assertEqual(m1.pressure, m2.pressure)
            for mode1, mode2 in zip(m1.size.modes, m2.size.modes):
                self.assertEqual(mode1.number, mode2.number)
                self.assertEqual(mode1.geom_mean_diam, mode2.geom_mean_diam)
                np.testing.assert_array_equal(
                    np.array(mode1.mass_fractions),
                    np.array(mode2.mass_fractions),
                )

    def test_lhs_different_seeds_produce_different_results(self):
        """Different seeds produce different ensembles."""
        ensemble1 = ppe.lhs(self.ensemble_spec, self.n, seed=1)
        ensemble2 = ppe.lhs(self.ensemble_spec, self.n, seed=2)
        temperatures1 = [m.temperature for m in ensemble1]
        temperatures2 = [m.temperature for m in ensemble2]
        self.assertFalse(
            all(t1 == t2 for t1, t2 in zip(temperatures1, temperatures2)),
            "Ensembles generated with different seeds should differ",
        )

    def test_lhs_seed_preserves_rng_state(self):
        """lhs() with a seed does not alter the global NumPy RNG state."""
        np.random.seed(0)
        reference = np.random.random(10)
        np.random.seed(0)
        ppe.lhs(self.ensemble_spec, self.n, seed=42)
        after = np.random.random(10)
        np.testing.assert_array_equal(reference, after)

    def test_temperature_sweep(self):
        ref_state = ppe.sample(self.ensemble_spec, 1).member(0)
        sweeps = ppe.AerosolParameterSweeps(
            temperature = ppe.LinearParameterSweep(273.0, 373.0, 100),
        )
        ensemble = ppe.sweep(ref_state, sweeps)
        self.assertEqual(100, len(ensemble))
        for i, member in enumerate(ensemble):
            Ti = 273.0 + 1.0*i
            self.assertTrue(abs(Ti - member.temperature) < 1e-12)

    def test_aitken_mode_number_conc_sweep(self):
        ref_state = ppe.sample(self.ensemble_spec, 1).member(0)
        sweeps = ppe.AerosolParameterSweeps(
            size = ppe.AerosolModalSizeParameterSweeps(
                modes = (None, # we sweep the number concentration in the aitken mode
                         ppe.AerosolModeParameterSweeps(
                            species = self.ensemble_spec.size.modes[1].species,
                            number = ppe.LogarithmicParameterSweep(3e7, 2e12, 100),
                         ),
                         None,
                         None),
            ),
        )
        ensemble = ppe.sweep(ref_state, sweeps)
        self.assertEqual(100, len(ensemble))
        for i, member in enumerate(ensemble):
            step = (log10(2e12) - log10(3e7)) / 100
            log_ni = log10(3e7) + i * step
            self.assertTrue(abs(log_ni - log10(member.size.modes[1].number)) < 1e-12)


def mock_lhs(n_factors, samples, criterion=None, iterations=None):
    """Returns a unique value per column"""
    cells = np.arange(samples * n_factors, dtype=float).reshape(samples, n_factors)
    return (cells + 0.5) / cells.size


@pytest.fixture
def pydoe_lhs():
    with mock.patch.object(ppe.pyDOE, 'lhs', side_effect=mock_lhs) as patched:
        yield patched


class TestLhsIndexing:

    def setup_method(self):
        self.N = 5
        self.so4 = aerosol.AerosolSpecies(name='SO4', molar_mass=97.071, density=1770)
        self.bc = aerosol.AerosolSpecies(name='BC', molar_mass=12.01, density=1000)
        self.ncl = aerosol.AerosolSpecies(name='Cl', molar_mass=58.44, density=1000)
        self.so2 = gas.GasSpecies(name='SO2', molar_mass=64.07)
        self.h2so4 = gas.GasSpecies(name='H2SO4', molar_mass=98.079)        
        self.identity = scipy.stats.uniform(0, 1)

    def make_mode(self, name, species):
        return aerosol.AerosolModeDistribution(
            name=name,
            species=species,
            number=self.identity,
            geom_mean_diam=self.identity,
            log10_geom_std_dev=self.identity,
            mass_fractions=tuple(self.identity for _ in species),
        )

    def make_spec(self, size):
        return ppe.EnsembleSpecification(
            name='lhs_indexing',
            aerosols=(self.so4, self.bc, self.ncl),
            gases=(so2, h2so4),
            size=size,
            gas_concs=(self.identity, self.identity),
            flux=self.identity,
            relative_humidity=self.identity,
            temperature=self.identity,
            pressure=self.identity,
            height=500,
        )

    def assert_gas_and_env_columns(self, ensemble, lhd, first):
        """Check values for gases and environmental data"""
        assert len(ensemble.gas_concs) == 2
        for g, conc in enumerate(ensemble.gas_concs):
            np.testing.assert_allclose(conc, lhd[:, first + g])
        np.testing.assert_allclose(ensemble.flux, lhd[:, first + 2])
        np.testing.assert_allclose(ensemble.relative_humidity, lhd[:, first + 3])
        np.testing.assert_allclose(ensemble.temperature, lhd[:, first + 4])
        np.testing.assert_allclose(ensemble.pressure, lhd[:, first + 5])

    @pytest.mark.parametrize(
        'size',
        [None, aerosol.AerosolModalSizeDistribution(modes=[])],
        ids=['no size distribution', 'empty mode list'],
    )
    def test_lhs_columns_without_aerosol_modes(self, pydoe_lhs, size):
        ensemble = ppe.lhs(self.make_spec(size), self.N)
        n_factors = 2 + 4  # 2 gases, flux, RH, temperature, pressure
        pydoe_lhs.assert_called_once_with(n_factors, self.N, None, None)
        self.assert_gas_and_env_columns(ensemble, mock_lhs(n_factors, self.N), first=0)

    def test_lhs_columns_with_aerosol_modes(self, pydoe_lhs):
        spec = self.make_spec(aerosol.AerosolModalSizeDistribution(modes=(
            self.make_mode('aitken', (self.so4, self.bc)),
            self.make_mode('accumulation', (self.so4, self.bc, self.ncl)),
        )))

        ensemble = ppe.lhs(spec, self.N)
        # columns  0-4:  aitken        number, diameter, std dev, 2 mass fractions
        # columns  5-10: accumulation  number, diameter, std dev, 3 mass fractions
        # columns 11-16: 2 gases, flux, RH, temperature, pressure
        n_factors = (3 + 2) + (3 + 3) + 2 + 4
        pydoe_lhs.assert_called_once_with(n_factors, self.N, None, None)
        lhd = mock_lhs(n_factors, self.N)

        assert [mode.name for mode in ensemble.size.modes] == ['aitken', 'accumulation']
        column = 0
        for mode in ensemble.size.modes:
            num_species = len(mode.species)
            np.testing.assert_allclose(mode.number, lhd[:, column])
            np.testing.assert_allclose(mode.geom_mean_diam, lhd[:, column + 1])
            np.testing.assert_allclose(mode.log10_geom_std_dev, lhd[:, column + 2])
            # lhs() normalizes the mass fractions after sampling them
            raw = lhd[:, column + 3:column + 3 + num_species]
            np.testing.assert_allclose(
                np.column_stack(mode.mass_fractions),
                raw / raw.sum(axis=1, keepdims=True),
            )
            column += 3 + num_species

        self.assert_gas_and_env_columns(ensemble, lhd, first=column)


def test_lhs_with_constant_parameters():
    """LHS supports parameters represented internally by Delta."""
    n = 10

    specification = ppe.EnsembleSpecification(
        name="constant_parameters",
        aerosols=(so4, soa),
        gases=(so2, h2so4),
        size=aerosol.AerosolModalSizeDistribution(
            modes=(
                aerosol.AerosolModeDistribution(
                    name="constant",
                    species=(so4, soa),
                    number=5e8,
                    geom_mean_diam=1e-7,
                    log10_geom_std_dev=log10(1.6),
                    mass_fractions=(0.4, 0.6),
                ),
            ),
        ),
        gas_concs=(1e4, 1e5),
        flux=0.0,
        relative_humidity=0.5,
        temperature=298.0,
        pressure=p0,
        height=h0,
    )

    ensemble = ppe.lhs(specification, n, seed=42)
    assert n == len(ensemble)

    mode = ensemble.size.modes[0]
    np.testing.assert_array_equal(mode.number, np.full(n, 5e8))
    np.testing.assert_array_equal(mode.geom_mean_diam, np.full(n, 1e-7))
    np.testing.assert_array_equal(
        mode.log10_geom_std_dev, np.full(n, log10(1.6)),
    )
    # Check shapes before member() can broadcast scalar environmental values.
    for values, expected in zip(ensemble.gas_concs, (1e4, 1e5)):
        assert np.shape(values) == (n,)
        np.testing.assert_array_equal(values, np.full(n, expected))
    for name, expected in (("flux", 0.0), ("relative_humidity", 0.5),
                           ("temperature", 298.0), ("pressure", p0)):
        values = getattr(ensemble, name)
        assert np.shape(values) == (n,)
        np.testing.assert_array_equal(values, np.full(n, expected))
    for values, expected in zip(mode.mass_fractions, (0.4, 0.6)):
        np.testing.assert_allclose(values, np.full(n, expected))
        assert values.shape == (n,)

    for member in ensemble:
        assert member.size.modes[0].number == 5e8
        assert member.size.modes[0].geom_mean_diam == 1e-7
        assert np.isclose(member.size.modes[0].log10_geom_std_dev, log10(1.6))
        assert np.isclose(member.size.modes[0].mass_fractions[0], 0.4)
        assert np.isclose(member.size.modes[0].mass_fractions[1], 0.6)


if __name__ == '__main__':
    unittest.main()
