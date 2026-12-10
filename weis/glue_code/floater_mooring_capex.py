"""Member-by-member substructure CAPEX from MED turbine paper, Sec. 3.3.

All masses are in kg and all monetary values are in EUR. The model implements
Eq. (1) and adds 4 EUR/kg of mooring mass. Supplier overheads, transport and
tow-out, which the paper adds after Eq. (1), are not included.

Each physical member must appear once, including repeated/symmetric members.
Use steel-only member masses (e.g. WISDEM member total_mass - ballast_mass),
including plates, stiffeners and frames, but excluding separately costed
ballast and secondary steel. Do not use the total ballasted platform mass.

Names and shapes follow modeling_options["floating"]["members"]["name"] and
["outer_shape"], in physical-member order. Classification uses the agreed
column, lower pontoon and upper pontoon naming rules. Pontoon shape factors
already include column joints.

The paper does not define f_s, f_h or ballast/secondary-steel unit costs. Here
f_s = f_h = 1 are configurable assumptions; nonzero ancillary masses require
explicit unit costs. No currency conversion is performed.
"""

import re

import numpy as np
import openmdao.api as om


# Appendix C, Table C.1; dimensionless fabrication factors.
SHAPE_FACTORS = {
    "circular_column": 1.00,
    "circular_pontoon": 1.11,
    "rectangular_pontoon": 0.89,
    "brace": 2.00,
    "truss": 2.00,
}


def _member_cost_rates(member_names, member_shapes, steel_unit_cost, mcf_ref, f_s, shape_factor_overrides):
    """Return the EUR/kg rate for each member in the supplied order."""
    factors = dict(SHAPE_FACTORS)
    if shape_factor_overrides is not None:
        factors.update(shape_factor_overrides)
    if not len(member_names) or len(member_names) != len(member_shapes):
        raise ValueError("Provide one shape for each floater member name.")
    for name, value in (("steel_unit_cost", steel_unit_cost), ("mcf_ref", mcf_ref), ("f_s", f_s)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    rates = []
    for k, (name, shape) in enumerate(zip(member_names, member_shapes)):
        if not isinstance(name, str) or not isinstance(shape, str):
            raise ValueError(f"Member {k}: name and shape must be strings.")
        name_lower, shape_lower = name.lower(), shape.lower()
        is_column = "column" in name_lower
        is_pontoon = "pontoon" in name_lower
        is_lower = "lower" in name_lower
        is_upper = "upper" in name_lower
        if (is_column and is_pontoon) or (is_pontoon and is_lower and is_upper):
            raise ValueError(f"Member {k} ({name!r}): ambiguous classification.")
        if is_column:
            member_type = "circular_column"
        elif is_pontoon and is_upper:
            member_type = "brace"
        elif is_pontoon and is_lower and shape_lower in ("circular", "rectangular"):
            member_type = f"{shape_lower}_pontoon"
        else:
            raise ValueError(f"Member {k} ({name!r}, shape {shape!r}): no matching classification rule.")
        phi = factors[member_type]
        if not np.isfinite(phi) or phi < 0:
            raise ValueError(f"Invalid shape factor for member {k}: {phi!r}.")
        rates.append(f_s * steel_unit_cost * (1.0 + mcf_ref * phi))
    return np.asarray(rates)


def user_floater_mooring_capex(member_masses, mooring_mass, member_names, member_shapes, *, steel_unit_cost=0.85, mcf_ref=3.0, f_s=1.0, f_h=1.0, ballast_mass=0.0, ballast_unit_cost=None, secondary_steel_mass=0.0, secondary_steel_unit_cost=None, shape_factor_overrides=None):
    """Return substructure CAPEX [EUR] using paper Eq. (1) plus moorings.

    ``member_masses`` is a 1-D sequence of steel masses [kg]; ``member_names``
    and ``member_shapes`` are equally sized sequences in the same order. ``mooring_mass``
    is the total mass [kg] to cost at 4 EUR/kg, as requested (no separate
    anchor cost is added). Ballast and secondary steel default to zero mass.
    All unit costs are EUR/kg; f_s, f_h, mcf_ref and shape factors are
    dimensionless. Missing ancillary unit costs are allowed only at zero mass.
    """
    masses = np.asarray(member_masses)
    rates = _member_cost_rates(member_names, member_shapes, steel_unit_cost, mcf_ref, f_s, shape_factor_overrides)
    if masses.shape != rates.shape:
        raise ValueError("member_masses must have one entry per member name and shape.")
    if not np.isfinite(f_h) or f_h < 0:
        raise ValueError("f_h must be finite and nonnegative.")
    for label, mass in (("member", masses), ("mooring", mooring_mass), ("ballast", ballast_mass), ("secondary steel", secondary_steel_mass)):
        if np.any(~np.isfinite(mass)) or np.any(np.real(mass) < 0):
            raise ValueError(f"{label} masses must be finite and nonnegative.")
    hull_cost = sum(mass * rate for mass, rate in zip(masses, rates))
    ancillary_cost = 0.0
    for label, mass, unit_cost in (("ballast", ballast_mass, ballast_unit_cost), ("secondary_steel", secondary_steel_mass, secondary_steel_unit_cost)):
        if unit_cost is None:
            if np.any(np.real(mass) != 0):
                raise ValueError(f"Set {label}_unit_cost in EUR/kg for nonzero {label}_mass; the paper does not specify this cost.")
        elif not np.isfinite(unit_cost) or unit_cost < 0:
            raise ValueError(f"{label}_unit_cost must be finite and nonnegative.")
        else:
            ancillary_cost += unit_cost * mass
    return hull_cost + f_h * ancillary_cost + 4.0 * mooring_mass


class FloaterMooringCAPEX(om.ExplicitComponent):
    """Member-based CAPEX component connected by the WEIS WindPark group.

    Example::

        FloaterMooringCAPEX(member_names=["column1", "lower_pontoon1"], member_shapes=["circular", "rectangular"])

    Pass names and shapes from modeling_options["floating"]["members"] as
    options. Connect each WISDEM member's steel mass to the corresponding
    index of ``member_masses``. WISDEM total_mass includes ballast; subtract
    member ballast_mass before connecting. Outputs are
    EUR amounts with no OpenMDAO units: the existing workflow's USD label must
    not be used to imply an automatic EUR/USD conversion.
    """

    def initialize(self):
        self.options.declare("member_names", types=(list, tuple))
        self.options.declare("member_shapes", types=(list, tuple))
        self.options.declare("shape_factor_overrides", default=None, allow_none=True)
        self.options.declare("steel_unit_cost", default=0.85)
        self.options.declare("mcf_ref", default=3.0)
        self.options.declare("f_s", default=1.0)
        self.options.declare("f_h", default=1.0)
        self.options.declare("ballast_unit_cost", default=None, allow_none=True)
        self.options.declare("secondary_steel_unit_cost", default=None, allow_none=True)

    def setup(self):
        self._cost_options = {name: self.options[name] for name in ("member_names", "member_shapes", "shape_factor_overrides", "steel_unit_cost", "mcf_ref", "f_s", "f_h", "ballast_unit_cost", "secondary_steel_unit_cost")}
        rates = _member_cost_rates(self.options["member_names"], self.options["member_shapes"], self.options["steel_unit_cost"], self.options["mcf_ref"], self.options["f_s"], self.options["shape_factor_overrides"])
        self._member_rates = rates
        self._member_output_names = [re.sub(r"[^a-zA-Z0-9_]", "_", name) for name in self.options["member_names"]]
        if len(set(self._member_output_names)) != len(self._member_output_names):
            raise ValueError("Member names must remain unique after replacing special characters with underscores.")
        self.add_input("member_masses", val=np.zeros(len(rates)), units="kg")
        for name in ("mooring_mass", "ballast_mass", "secondary_steel_mass"):
            self.add_input(name, val=0.0, units="kg")
        self.add_output("capex_floater", val=0.0, desc="Floater Eq. (1) [EUR]")
        self.add_output("capex_moorings", val=0.0, desc="Moorings [EUR]")
        self.add_output("capex_floater_moorings", val=0.0, desc="Substructure [EUR]")
        self.add_output("sub_capex_floater", val=0.0, desc="Total floater cost, including configured ancillary costs [EUR]")
        self.add_output("sub_capex_moorings", val=0.0, desc="Total mooring cost [EUR]")
        for k, name in enumerate(self._member_output_names):
            self.add_output(f"sub_capex_mass_{name}", val=0.0, units="kg", desc=f"Steel mass of {self.options['member_names'][k]}, excluding ballast")
            self.add_output(f"sub_capex_cost_{name}", val=0.0, desc=f"Steel and fabrication cost of {self.options['member_names'][k]} [EUR]")
            self.declare_partials(f"sub_capex_mass_{name}", "member_masses", rows=[0], cols=[k], val=1.0)
            self.declare_partials(f"sub_capex_cost_{name}", "member_masses", rows=[0], cols=[k], val=rates[k])

        for output in ("capex_floater", "capex_floater_moorings", "sub_capex_floater"):
            self.declare_partials(output, "member_masses", val=rates)
            for mass_name, cost_name in (("ballast_mass", "ballast_unit_cost"), ("secondary_steel_mass", "secondary_steel_unit_cost")):
                cost = self.options[cost_name]
                if cost is not None and cost * self.options["f_h"] != 0:
                    self.declare_partials(output, mass_name, val=self.options["f_h"] * cost)
        for output in ("capex_moorings", "capex_floater_moorings", "sub_capex_moorings"):
            self.declare_partials(output, "mooring_mass", val=4.0)

    def compute(self, inputs, outputs):
        floater_cost = user_floater_mooring_capex(inputs["member_masses"], 0.0, ballast_mass=inputs["ballast_mass"], secondary_steel_mass=inputs["secondary_steel_mass"], **self._cost_options)
        mooring_cost = 4.0 * inputs["mooring_mass"]
        if np.any(~np.isfinite(inputs["mooring_mass"])) or np.any(np.real(inputs["mooring_mass"]) < 0):
            raise ValueError("mooring mass must be finite and nonnegative.")
        outputs["capex_floater"] = floater_cost
        outputs["capex_moorings"] = mooring_cost
        outputs["capex_floater_moorings"] = floater_cost + mooring_cost
        outputs["sub_capex_floater"] = floater_cost
        outputs["sub_capex_moorings"] = mooring_cost
        for k, name in enumerate(self._member_output_names):
            outputs[f"sub_capex_mass_{name}"] = inputs["member_masses"][k]
            outputs[f"sub_capex_cost_{name}"] = inputs["member_masses"][k] * self._member_rates[k]


def connect_floater_mooring_capex(model, modeling_options):
    """Connect physical WISDEM members and moorings to the paper cost model.

    Geometry YAML names/shapes are retained in modeling_options. Iterate over
    physical members, not name2idx (which indexes linked design groups).
    Ancillary masses remain at zero until their unit costs are specified.
    """
    members = modeling_options["floating"]["members"]
    n_members = members["n_members"]
    if n_members != len(members["name"]) or n_members != len(members["outer_shape"]) or n_members < 1:
        raise ValueError("Floating member names and shapes must match n_members > 0.")
    variables = {"member_masses": {"val": np.zeros(n_members), "units": "kg"}}
    for k in range(n_members):
        variables[f"mass{k}"] = {"val": 0.0, "units": "kg"}
        variables[f"ballast{k}"] = {"val": 0.0, "units": "kg"}
    expressions = [f"member_masses[{k}] = mass{k}[0] - ballast{k}[0]" for k in range(n_members)]
    model.add_subsystem("floater_member_masses", om.ExecComp(expressions, **variables))
    model.add_subsystem("floater_mooring_capex", FloaterMooringCAPEX(member_names=members["name"], member_shapes=members["outer_shape"]))
    for k in range(n_members):
        model.connect(f"floatingse.member{k}.total_mass", f"floater_member_masses.mass{k}")
        model.connect(f"floatingse.member{k}.ballast_mass", f"floater_member_masses.ballast{k}")
    model.connect("floater_member_masses.member_masses", "floater_mooring_capex.member_masses")
    model.connect("floatingse.mooring_mass", "floater_mooring_capex.mooring_mass")
