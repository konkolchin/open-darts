"""Isothermal three-phase compositional model with eight components.

The primary variables are pressure and seven independent mole fractions, so the
operator interpolator is eight-dimensional. Water is the last component and
stays in the aqueous phase. The other seven components split between gas and
oil with constant K-values.
"""

import numpy as np
from darts.models.darts_model import DartsModel
from darts.nonlinear_solvers import ChopSpec, NewtonSolver
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.density import DensityBasic, DensityBrineCO2
from darts.physics.properties.flash import ConstantK
from darts.reservoirs.struct_reservoir import StructReservoir


class Model(DartsModel):
    """1000-cell box with CO2, C1–C5, H2S, and water."""

    def __init__(self):
        super().__init__()

        self.timer.node["initialization"].start()
        self.set_reservoir()
        self.set_physics()
        self.timer.node["initialization"].stop()

    def set_solver(self):
        self.ts_control.dt_first = 0.001
        self.ts_control.dt_min = 1e-15
        self.ts_control.dt_mult = 2
        self.ts_control.dt_max = 1
        self.ts_control.runtime = 100
        super().set_solver()
        self.nonlinear_solver = NewtonSolver(
            tolerance=1e-2, max_iterations=10, chop=ChopSpec(mode="local")
        )
        self.linear_solver.spec.tolerance = 1e-3
        self.linear_solver.spec.max_iterations = 50

    def set_reservoir(self):
        nx = 1000
        self.reservoir = StructReservoir(
            self.timer,
            nx=nx,
            ny=1,
            nz=1,
            dx=1,
            dy=10,
            dz=10,
            permx=100,
            permy=100,
            permz=10,
            poro=0.3,
            depth=1000,
        )

    def set_wells(self):
        self.reservoir.add_well("I1")
        self.reservoir.add_perforation("I1", res_cell_idx=(1, 1, 1))
        self.reservoir.add_well("P1")
        self.reservoir.add_perforation("P1", res_cell_idx=(self.reservoir.nx, 1, 1))

    def set_physics(self):
        """Constant-K gas/oil split plus an aqueous phase that holds the water."""
        zero = 1e-8
        epsilon = 1e-9
        components = ["CO2", "C1", "C2", "C3", "C4", "C5", "H2S", "H2O"]
        phases = ["gas", "oil", "wat"]
        nc = len(components)
        n_hc = nc - 1
        mw = [44.01, 16.04, 30.07, 44.10, 58.12, 72.15, 34.081, 18.015]
        # Ki = yi/xi for the seven non-water components, lightest first.
        k_values = [4.0, 2.0, 1.2, 0.5, 0.2, 0.08, 1e-2]

        self.inj_composition = [zero] * n_hc
        self.inj_composition[0] = 1.0 - (n_hc - 1) * zero
        # Independent initial mole fractions. Water is the remainder.
        self.ini_stream = [0.08, 0.12, 0.10, 0.10, 0.10, 0.08, 0.12]

        property_container = ModelProperties(
            phases_name=phases, components_name=components, Mw=mw, eps_z=epsilon
        )
        property_container.flash_ev = ConstantK(n_hc, k_values, zero)
        property_container.density_ev = {
            "gas": DensityBasic(compr=1e-3, dens0=200),
            "oil": DensityBasic(compr=1e-5, dens0=600),
            "wat": DensityBrineCO2(components, compr=1e-5, dens0=1000, co2_mult=0),
        }
        property_container.viscosity_ev = {
            "gas": ConstFunc(0.05),
            "oil": ConstFunc(0.5),
            "wat": ConstFunc(0.5),
        }
        property_container.rel_perm_ev = {
            "gas": PhaseRelPerm("gas"),
            "oil": PhaseRelPerm("oil"),
            "wat": PhaseRelPerm("wat"),
        }

        self.physics = PhysicsBase(
            components,
            phases,
            self.timer,
            state_spec=PhysicsBase.StateSpecification.P,
            axes_step=[1.5] + [5e-3] * n_hc,
            axes_origin=[1.0] + [epsilon] * n_hc,
            epsilon_z=epsilon,
            extrapolation_flag=True,
        )
        self.physics.add_property_region(property_container)

    def set_initial_conditions(self):
        input_distribution = {self.physics.vars[0]: 50.0}
        for i, composition in enumerate(self.ini_stream):
            input_distribution[self.physics.vars[i + 1]] = composition
        return self.physics.set_initial_conditions_from_array(
            mesh=self.reservoir.mesh, input_distribution=input_distribution
        )

    def set_well_controls(self):
        from darts.engines import well_control_iface

        for i, well in enumerate(self.reservoir.wells):
            if i == 0:
                self.physics.set_well_controls(
                    wctrl=well.control,
                    control_type=well_control_iface.MOLAR_RATE,
                    is_inj=True,
                    target=20.0,
                    phase_name="gas",
                    inj_composition=self.inj_composition,
                )
            else:
                self.physics.set_well_controls(
                    wctrl=well.control,
                    control_type=well_control_iface.BHP,
                    is_inj=False,
                    target=50.0,
                )


class ModelProperties(PropertyContainer):
    """Gas/oil constant-K flash. The last component is pure water."""

    def __init__(self, phases_name, components_name, Mw, eps_z=1e-11):
        super().__init__(phases_name, components_name, Mw, eps_z=eps_z, temperature=1.0)

    def run_flash(self, pressure, temperature, zc, evaluate_PT: bool = None):
        # evaluate_PT is part of the PropertyContainer interface. This flash is isothermal.
        zc_r = zc[:-1] / (1 - zc[-1])
        self.flash_ev.evaluate(pressure, temperature, zc_r)
        self.temperature = temperature
        flash_results = self.flash_ev.get_flash_results()
        nu = np.array(flash_results.nu)
        xr = np.array(flash_results.X).reshape(self.nph - 1, self.nc - 1)
        vapor = nu[0]

        if vapor <= 0:
            vapor = 0
            xr[1] = zc_r
            phases_present = [1, 2]
        elif vapor >= 1:
            vapor = 1
            xr[0] = zc_r
            phases_present = [0, 2]
        else:
            phases_present = [0, 1, 2]

        for i in range(self.nc - 1):
            for j in range(2):
                self.x[j][i] = xr[j][i]

        self.x[-1][-1] = 1

        self.nu[0] = vapor * (1 - zc[-1])
        self.nu[1] = (1 - vapor) * (1 - zc[-1])
        self.nu[2] = zc[-1]

        return np.array(phases_present, dtype=np.intp)
