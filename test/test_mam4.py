# unit tests for the ambrs.mam4 package

import ambrs.aerosol as aerosol
import ambrs.gas as gas
import ambrs.ppe as ppe
from ambrs.scenario import Scenario
import ambrs.mam4 as mam4

from math import log10
import numpy as np
import os
import scipy.stats
import tempfile
import unittest
from unittest.mock import patch

# relevant aerosol and gas species
so4 = aerosol.AerosolSpecies(
    name='SO4',
    molar_mass = 97.071, # NOTE: 1000x smaller than "molecular weight"!
    density = 1770,
    hygroscopicity = 0.507,
)
pom = aerosol.AerosolSpecies(
    name='POM',
    molar_mass = 12.01,
    density = 1000,
    hygroscopicity = 0.5,
)
soa = aerosol.AerosolSpecies(
    name='SOA',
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
    name='DST',
    molar_mass = 135.065,
    density = 1000,
    hygroscopicity = 0.5,
)
ncl = aerosol.AerosolSpecies(
    name='NCL',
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

class TestMAM4AerosolModel(unittest.TestCase):
    """Unit tests for ambr.mam4.AerosolModel"""

    def setUp(self):
        self.n = 100
        self.ensemble_spec = ppe.EnsembleSpecification(
            name = 'mam4_ensemble',
            aerosol_state = aerosol.AerosolModalSizeDistribution(
                modes = [
                    aerosol.AerosolModeDistribution(
                        name = "accumulation",
                        number = scipy.stats.loguniform(3e7, 2e12),
                        geom_mean_diam = scipy.stats.loguniform(0.5e-7, 1.1e-7),
                        log10_geom_std_dev = log10(1.6),
                        mass_fractions = {
                            so4: scipy.stats.uniform(0, 1),
                            pom: scipy.stats.uniform(0, 1),
                            soa: scipy.stats.uniform(0, 1),
                            bc: scipy.stats.uniform(0, 1),
                            dst: scipy.stats.uniform(0, 1),
                            ncl: scipy.stats.uniform(0, 1),
                        },
                    ),
                    aerosol.AerosolModeDistribution(
                        name = "aitken",
                        number = scipy.stats.loguniform(3e7, 2e12),
                        geom_mean_diam = scipy.stats.loguniform(0.5e-8, 3e-8),
                        log10_geom_std_dev = log10(1.6),
                        mass_fractions = {
                            so4: scipy.stats.uniform(0, 1),
                            soa: scipy.stats.uniform(0, 1),
                            ncl: scipy.stats.uniform(0, 1),
                        },
                    ),
                    aerosol.AerosolModeDistribution(
                        name = "coarse",
                        number = scipy.stats.loguniform(3e7, 2e12),
                        geom_mean_diam = scipy.stats.loguniform(1e-6, 2e-6),
                        log10_geom_std_dev = log10(1.8),
                        mass_fractions = {
                            dst: scipy.stats.uniform(0, 1),
                            ncl: scipy.stats.uniform(0, 1),
                            so4: scipy.stats.uniform(0, 1),
                            bc: scipy.stats.uniform(0, 1),
                            pom: scipy.stats.uniform(0, 1),
                            soa: scipy.stats.uniform(0, 1),
                        },
                    ),
                    aerosol.AerosolModeDistribution(
                        name = "primary carbon",
                        number = scipy.stats.loguniform(3e7, 2e12),
                        geom_mean_diam = scipy.stats.loguniform(1e-8, 6e-8),
                        log10_geom_std_dev = log10(1.8),
                        mass_fractions = {
                            pom: scipy.stats.uniform(0, 1),
                            bc: scipy.stats.uniform(0, 1),
                        },
                    ),
                ],
            ),
            gas_state = {
                species: scipy.stats.loguniform(1e5, 1e6)
                for species in (so2, h2so4)
            },
            flux = scipy.stats.loguniform(1e-2*1e-9, 1e1*1e-9),
            relative_humidity = scipy.stats.loguniform(1e-5, 0.99),
            temperature = scipy.stats.uniform(240, 310),
            pressure = p0,
            height = h0,
        )
        self.ensemble = ppe.sample(self.ensemble_spec, self.n)

    def test_create_input(self):
        processes = aerosol.AerosolProcesses(
            aging = True,
            coagulation = True,
        )
        scenario = self.ensemble.member(0)
        dt = 4.0
        nstep = 100
        model = mam4.AerosolModel(processes)
        input = model.create_input(scenario, dt, nstep)

        # timestepping parameters
        self.assertTrue(abs(dt - input.mam_dt) < 1e-12)
        self.assertTrue(nstep, input.mam_nstep)

        # aerosol processes
        self.assertFalse(input.mdo_gaschem)
        self.assertFalse(input.mdo_gasaerexch)
        self.assertTrue(input.mdo_rename)
        self.assertFalse(input.mdo_newnuc)
        self.assertTrue(input.mdo_coag)

        # atmospheric conditions
        self.assertTrue(abs(scenario.temperature - input.temp) < 1e-12)
        self.assertTrue(abs(scenario.pressure - input.press) < 1e-12)
        self.assertTrue(abs(scenario.relative_humidity - input.RH_CLEA) < 1e-12)

        # modal number concentrations
        self.assertTrue(abs(scenario.aerosol_state.modes[0].number - input.numc1) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[1].number - input.numc2) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[2].number - input.numc3) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[3].number - input.numc4) < 1e-12)

        # accumulation mode species mass fractions
        self.assertEqual('accumulation', scenario.aerosol_state.modes[0].name)
        self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[so4] - input.mfso41) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[pom] - input.mfpom1) < 1e-12)
        # FIXME: vvv we need to disambiguate POM and SOA (both OC in MOSAIC)
        #self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[2] - input.mfsoa1) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[bc] - input.mfbc1)  < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[dst] - input.mfdst1) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[ncl] - input.mfncl1) < 1e-12)

        # aitken mode species mass fractions
        self.assertEqual('aitken', scenario.aerosol_state.modes[1].name)
        self.assertTrue(abs(scenario.aerosol_state.modes[1].mass_fractions[so4] - input.mfso42) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[1].mass_fractions[soa] - input.mfsoa2) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[1].mass_fractions[ncl] - input.mfncl2) < 1e-12)

        # coarse mode species mass fractions
        self.assertEqual('coarse', scenario.aerosol_state.modes[2].name)
        self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[dst] - input.mfdst3) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[ncl] - input.mfncl3) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[so4] - input.mfso43) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[bc] - input.mfbc3)  < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[pom] - input.mfpom3) < 1e-12)
        # FIXME: vvv we need to disambiguate POM and SOA (both OC in MOSAIC)
        #self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[5] - input.mfsoa3) < 1e-12)

        # primary carbon species mass fractions
        self.assertEqual('primary carbon', scenario.aerosol_state.modes[3].name)
        self.assertTrue(abs(scenario.aerosol_state.modes[3].mass_fractions[pom] - input.mfpom4) < 1e-12)
        self.assertTrue(abs(scenario.aerosol_state.modes[3].mass_fractions[bc] - input.mfbc4)  < 1e-12)

        # test that passing invalid parameters raises exceptions appropriately
        bad_scenario = scenario
        bad_scenario.aerosol_state = None
        bad_args = [bad_scenario, dt, nstep]
        self.assertRaises(TypeError, model.create_input, *bad_args)

        bad_dt = 0
        bad_args = [scenario, bad_dt, nstep]
        self.assertRaises(ValueError, model.create_input, *bad_args)

        bad_nstep = 0
        bad_args = [scenario, dt, bad_nstep]
        self.assertRaises(ValueError, model.create_input, *bad_args)

    def test_create_inputs(self):
        processes = aerosol.AerosolProcesses(
            aging = True,
            coagulation = True,
        )
        dt = 4.0
        nstep = 100

        model = mam4.AerosolModel(processes)
        inputs = model.create_inputs(self.ensemble, dt, nstep)
        for i, input in enumerate(inputs):
            scenario = self.ensemble.member(i)

            # timestepping parameters
            self.assertTrue(abs(dt - input.mam_dt) < 1e-12)
            self.assertTrue(nstep, input.mam_nstep)

            # aerosol processes
            self.assertFalse(input.mdo_gaschem)
            self.assertFalse(input.mdo_gasaerexch)
            self.assertTrue(input.mdo_rename)
            self.assertFalse(input.mdo_newnuc)
            self.assertTrue(True, input.mdo_coag)

            # atmospheric conditions
            self.assertTrue(abs(scenario.temperature - input.temp) < 1e-12)
            self.assertTrue(abs(scenario.pressure - input.press) < 1e-12)
            self.assertTrue(abs(scenario.relative_humidity - input.RH_CLEA) < 1e-12)

            # modal number concentrations
            self.assertTrue(abs(scenario.aerosol_state.modes[0].number - input.numc1) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[1].number - input.numc2) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[2].number - input.numc3) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[3].number - input.numc4) < 1e-12)

            # accumulation mode species mass fractions
            self.assertEqual('accumulation', scenario.aerosol_state.modes[0].name)
            self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[so4] - input.mfso41) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[pom] - input.mfpom1) < 1e-12)
            # FIXME: vvv we need to disambiguate POM and SOA (both OC in MOSAIC)
            #self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[2] - input.mfsoa1) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[bc] - input.mfbc1)  < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[dst] - input.mfdst1) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[0].mass_fractions[ncl] - input.mfncl1) < 1e-12)

            # aitken mode species mass fractions
            self.assertEqual('aitken', scenario.aerosol_state.modes[1].name)
            self.assertTrue(abs(scenario.aerosol_state.modes[1].mass_fractions[so4] - input.mfso42) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[1].mass_fractions[soa] - input.mfsoa2) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[1].mass_fractions[ncl] - input.mfncl2) < 1e-12)

            # coarse mode species mass fractions
            self.assertEqual('coarse', scenario.aerosol_state.modes[2].name)
            self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[dst] - input.mfdst3) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[ncl] - input.mfncl3) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[so4] - input.mfso43) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[bc] - input.mfbc3)  < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[pom] - input.mfpom3) < 1e-12)
            # FIXME: vvv we need to disambiguate POM and SOA (both OC in MOSAIC)
            #self.assertTrue(abs(scenario.aerosol_state.modes[2].mass_fractions[5] - input.mfsoa3) < 1e-12)

            # primary carbon species mass fractions
            self.assertEqual('primary carbon', scenario.aerosol_state.modes[3].name)
            self.assertTrue(abs(scenario.aerosol_state.modes[3].mass_fractions[pom] - input.mfpom4) < 1e-12)
            self.assertTrue(abs(scenario.aerosol_state.modes[3].mass_fractions[bc] - input.mfbc4)  < 1e-12)

        # test that passing invalid parameters raises exceptions appropriately
        bad_ensemble = ppe.Ensemble(
            aerosol_state = None,
            gas_state = self.ensemble.gas_state,
            flux = self.ensemble.flux,
            relative_humidity = self.ensemble.relative_humidity,
            temperature = self.ensemble.temperature,
            pressure = self.ensemble.pressure,
            height = self.ensemble.height,
            specification = self.ensemble.specification,
        )
        bad_args = [bad_ensemble, dt, nstep]
        self.assertRaises(TypeError, model.create_inputs, *bad_args)

        bad_dt = 0
        bad_args = [self.ensemble, bad_dt, nstep]
        self.assertRaises(ValueError, model.create_inputs, *bad_args)

        bad_nstep = 0
        bad_args = [self.ensemble, dt, bad_nstep]
        self.assertRaises(ValueError, model.create_inputs, *bad_args)

    def test_write_input_files(self):
        processes = aerosol.AerosolProcesses(
            aging = True,
            coagulation = True,
        )
        scenario = self.ensemble.member(0)
        dt = 4.0
        nstep = 100
        model = mam4.AerosolModel(processes)
        input = model.create_input(scenario, dt, nstep)
        temp_dir = tempfile.TemporaryDirectory()
        model.write_input_files(input, temp_dir.name, 'namelist')
        self.assertTrue(os.path.exists(os.path.join(temp_dir.name, 'namelist')))
        temp_dir.cleanup()

class TestMAM4InputHelpers(unittest.TestCase):
    def test_get_mam_input_reads_value_from_temporary_namelist(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            namelist = os.path.join(temp_dir, "smoke_test.nl")
            with open(namelist, "w") as f:
                f.write("&inputs\n")
                f.write("  temp = 285.5,\n")
                f.write("  press = 101325.0,\n")
                f.write("/\n")

            self.assertEqual(mam4.get_mam_input("temp", namelist), 285.5)
            self.assertEqual(mam4.get_mam_input("press", namelist), 101325.0)

    @staticmethod
    def make_scenario():
        aerosol_state = aerosol.AerosolModalSizePopulation(
            modes=(
                aerosol.AerosolModePopulation(
                    name="accumulation",
                    number=1.0e8,
                    geom_mean_diam=1.0e-7,
                    log10_geom_std_dev=log10(1.6),
                    mass_fractions={so4: 1.0},
                ),
            ),
        )
        return Scenario(
            aerosol_state=aerosol_state,
            gas_state={
                so2: 2.0e-9,
                h2so4: 3.0e-9
            },
            flux=0.0,
            relative_humidity=0.45,
            temperature=287.0,
            pressure=91234.0,
            height=h0,
        )

    def test_retrieve_initial_state_uses_scenario_pressure(self):
        scenario = self.make_scenario()

        with patch.object(mam4, "get_mam_input", return_value=1.0), \
             patch.object(mam4, "build_population", return_value=object()), \
             patch.object(mam4, "build_gas_mixture", return_value=object()):
            output = mam4.retrieve_model_state(
                "case",
                scenario,
                timestep=1,
            )

        self.assertEqual(output.thermodynamics["T"], scenario.temperature)
        self.assertEqual(output.thermodynamics["p"], scenario.pressure)
        self.assertNotEqual(
            output.thermodynamics["p"],
            output.thermodynamics["T"],
        )

    def test_retrieve_later_state_uses_scenario_pressure(self):
        scenario = self.make_scenario()
        fake_dataset = unittest.mock.MagicMock()
        fake_dataset.variables = {"h2so4_gas": np.array([1.0e-9])}

        with patch.object(mam4, "Dataset", return_value=fake_dataset), \
             patch.object(mam4, "build_population", return_value=object()), \
             patch.object(mam4, "build_gas_mixture", return_value=object()):
            output = mam4.retrieve_model_state(
                "case",
                scenario,
                timestep=2,
            )

        self.assertEqual(output.thermodynamics["T"], scenario.temperature)
        self.assertEqual(output.thermodynamics["p"], scenario.pressure)
        self.assertNotEqual(
            output.thermodynamics["p"],
            output.thermodynamics["T"],
        )

class TestMAM4GasMixingRatios(unittest.TestCase):
    def make_aerosol_state(self):
        return aerosol.AerosolModalSizePopulation(
            modes=(
                aerosol.AerosolModePopulation(
                    name="accumulation",
                    number=1.0e8,
                    geom_mean_diam=1.0e-7,
                    log10_geom_std_dev=log10(1.6),
                    mass_fractions={
                        so4: 0.2,
                        pom: 0.2,
                        soa: 0.1,
                        bc: 0.1,
                        dst: 0.2,
                        ncl: 0.2
                    },
                ),
            ),
        )

    def make_scenario(self, gas_state):
        return Scenario(
            aerosol_state=self.make_aerosol_state(),
            gas_state=gas_state,
            flux=0.0,
            relative_humidity=0.5,
            temperature=290.0,
            pressure=p0,
            height=h0,
        )

    def test_gas_mixing_ratios_requires_so2(self):
        scenario = self.make_scenario({h2so4: 1.0e-9})

        with self.assertRaisesRegex(ValueError, "SO2 gas not found"):
            mam4.GasMixingRatios(scenario)

    def test_gas_mixing_ratios_requires_h2so4(self):
        scenario = self.make_scenario({so2: 1.0e-9})

        with self.assertRaisesRegex(ValueError, "H2SO4 gas not found"):
            mam4.GasMixingRatios(scenario)

    def test_gas_mixing_ratios_converts_known_gases(self):
        scenario = self.make_scenario({so2: 2.0e-9, h2so4: 3.0e-9})

        ratios = mam4.GasMixingRatios(scenario)

        self.assertAlmostEqual(ratios.SO2, 2.0e-9 * so2.molar_mass / mam4.dry_air_molar_mass)
        self.assertAlmostEqual(ratios.H2SO4, 3.0e-9 * h2so4.molar_mass / mam4.dry_air_molar_mass)
        self.assertEqual(ratios.SOAG, 0.0)


if __name__ == '__main__':
    unittest.main()
