"""

Copyright © 2024 Robert Behrens de Luna. All rights reserved.

This software project and all associated files are protected by copyright and may not
be copied, distributed, or modified without the express written permission of the 
copyright holder.

A significant portion of this project relies on code from the WISDEM/WEIS repository (https://github.com/WISDEM/WEIS),
which is licensed under the Apache 2.0 License. The terms of the Apache 2.0 License apply to those parts and can be
found in the LICENSE file. The remainder of the code, as indicated by this copyright notice, is protected by copyright
and may not be used without authorization.

"""

import numpy as np
import pandas as pd
import os
import re
import shutil
import sys
import copy
import glob
import logging
import pickle
import subprocess
from pathlib import Path
from scipy.interpolate                      import PchipInterpolator
from openmdao.api                           import ExplicitComponent
from wisdem.commonse import NFREQ
from wisdem.commonse.cylinder_member import get_nfull
import wisdem.commonse.utilities              as util
from wisdem.rotorse.rotor_power             import eval_unsteady
from wisdem.floatingse.floating_frame import NULL, NNODES_MAX, NELEM_MAX
from weis.dlc_driver.dlc_generator    import DLCGenerator
from weis.dlc_driver.dlc_generator    import DLCInstance, get_dlc_label_for_aep
from weis.aeroelasticse.CaseGen_General import CaseGen_General
from functools import partial
from pCrunch import PowerProduction
from weis.aeroelasticse.FAST_wrapper import Turbsim_wrapper, IEC_CoherentGusts
from weis.aeroelasticse.utils import generate_wind_files
from weis.aeroelasticse.utils import OLAFParams
from rosco.toolbox import control_interface as ROSCO_ci
from pCrunch.io import OpenFASTOutput
from pCrunch import LoadsAnalysis, PowerProduction, FatigueParams
from weis.control.dtqp_wrapper          import dtqp_wrapper
from weis.aeroelasticse.CaseGen_General import case_naming
from wisdem.inputs import load_yaml, write_yaml
## neccessary inputs:
import wisdem.commonse.cross_sections as cs
import yaml
from weis.aeroelasticse.mooring_fatigue import (
    fatigue_damage,
    fatigue_load_sum,
    line_local_stations,
    select_uls_case_ids,
    validate_stations,
)

from openfast_io.FAST_reader import InputReader_OpenFAST

from weis.aeroelasticse.QBlade_writer         import InputWriter_QBlade
import weis.aeroelasticse.QBlade_wrapper as qbwrap
import random
import base64


_encoded_version = 'MS4xLjA='
__version__ = base64.b64decode(_encoded_version).decode('utf-8')

logger = logging.getLogger("wisdem/weis") 

weis_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

def make_coarse_grid(s_grid, diam):

    s_coarse = [s_grid[0]]
    slope = np.diff(diam) / np.diff(s_grid)

    for k in range(slope.size-1):
        if np.abs(slope[k]-slope[k+1]) > 1e-2:
            s_coarse.append(s_grid[k+1])
    s_coarse.append(s_grid[-1])
    return np.array(s_coarse)

class QBLADELoadCases(ExplicitComponent):
    def initialize(self):
        self.options.declare('modeling_options')
        self.options.declare('opt_options')
        self.options.declare('wt_init')
        self.options.declare('cache', default=None)

    def setup(self):
        # iteration counter used as model name appendix
        self.qb_inumber = 0

        # Fixed-load outer-loop support.
        # When modeling_options['QBlade']['freeze_loads'] is True, these attributes
        # are used by the outer loop script to freeze QBlade outputs between optimizer
        # evaluations.  They are never set automatically — the outer loop script is
        # responsible for toggling freeze_mode explicitly.
        self.freeze_mode = False     # set to True by the outer loop after each QBlade run
        self._frozen_outputs = {}    # populated at the end of the first successful QBlade run
        self._frozen_tower_fatigue_metadata = None  # populated alongside _frozen_outputs when TowerFatigue.flag=True
        
        modopt = self.options['modeling_options']
        rotorse_options  = modopt['WISDEM']['RotorSE']
        mat_init_options = modopt['materials']
        self.n_blades      = modopt['assembly']['number_of_blades']
        self.n_span        = n_span    = rotorse_options['n_span']
        self.n_pc          = n_pc      = rotorse_options['n_pc']
        self.n_mooring_lines = (modopt["mooring"]["n_lines"] if modopt["flags"]["mooring"] else 0)


        constraints = self.options["opt_options"].get("constraints", {})
        floating_constraints = constraints.get("floating", {})
        self.mooring_uls_safety_factor = floating_constraints.get("moor_axial_load_ratio", {}).get("safety_factor", 2.4)
        damage_constraints = constraints.get("damage", {})
        self.mooring_fatigue_options = modopt.get("MooringsFatigue", {})
        self.mooring_fatigue_constraint_options = damage_constraints.get("mooring_fatigue", {})
        self.mooring_fatigue_active = bool(self.mooring_fatigue_options.get("flag", False))
        self.tower_fatigue_active = bool(modopt.get("TowerFatigue", {}).get("flag", False))
        self.fatigue_requested = self.tower_fatigue_active or self.mooring_fatigue_active
        self._qblade_case_name_to_id = {}
        self._qblade_result_names = ()
        self._fatigue_case_ids = ()
        self._mooring_fatigue_case_ids = ()
        self._mooring_fatigue_uses_custom_cases = False
        self._uls_case_ids = ()
        self._mooring_fatigue_per_case = None  # (case_ids, probabilities, load_sum_per_case[line, station, case])

        configured_dlc_labels = [str(dlc.get("DLC")) for dlc in modopt.get("DLC_driver", {}).get("DLCs", [])]
        if self.tower_fatigue_active:
            if (not modopt["QBlade"]["simulation"].get("DLCGenerator", False) or "Custom" not in configured_dlc_labels):
                raise ValueError(f"Tower fatigue requires DLCGenerator=True and at least one Custom DLC. Configured DLCs: {configured_dlc_labels}")
        if self.mooring_fatigue_active:
            if not modopt["QBlade"]["simulation"].get("DLCGenerator", False):
                raise ValueError("Mooring fatigue requires DLCGenerator=True.")
            if not configured_dlc_labels:
                raise ValueError("Mooring fatigue requires at least one configured DLC (Custom or an IEC DLC such as 1.1 or 1.6).")
        if self.fatigue_requested:
            if modopt["QBlade"]["Turbine"].get("NOSTRUCTURE", False):
                raise ValueError("Tower or mooring fatigue requires QBlade structural outputs; NOSTRUCTURE must be False.")

        self.mooring_fatigue_stations = tuple(self.mooring_fatigue_options.get("stations", []))
        self.qblade_fatigue_stations_by_line = np.empty((self.n_mooring_lines, 0))

        if self.mooring_fatigue_active:
            if not modopt["QBlade"]["flag"]:
                raise ValueError("Mooring fatigue requires QBlade.flag=True.")

            if not modopt["flags"]["mooring"]:
                raise ValueError("Mooring fatigue requires the mooring model.")

            if modopt["QBlade"]["from_qblade"]:
                raise ValueError( "Current mooring fatigue implementation requires from_qblade=False so that the current mooring MBL is available from WISDEM.")

            validate_stations(self.mooring_fatigue_stations)
            mooropt = modopt["mooring"]
            node_types = dict(zip(mooropt["node_names"], mooropt["node_type"]))
            try:
                node1_types = [node_types[name] for name in mooropt["node1"]]
                node2_types = [node_types[name] for name in mooropt["node2"]]
            except KeyError as exc:
                raise ValueError(f"Mooring line references unknown node {exc.args[0]!r}.") from exc
            self.qblade_fatigue_stations_by_line = line_local_stations(
                node1_types, node2_types, self.mooring_fatigue_stations
            )


        # Environmental Conditions needed regardless of where model comes from
        self.add_input('V_cutin',     val=0.0, units='m/s',      desc='Minimum wind speed where turbine operates (cut-in)')
        self.add_input('V_cutout',    val=0.0, units='m/s',      desc='Maximum wind speed where turbine operates (cut-out)')
        self.add_input('Vrated',      val=0.0, units='m/s',      desc='rated wind speed')
        self.add_discrete_input('turbulence_class', val='B', desc='IEC turbulence class')
        self.add_discrete_input('turbine_class',    val='I', desc='IEC turbine class')
        self.add_input('shearExp',    val=0.0,                   desc='shear exponent')

        if not self.options['modeling_options']['QBlade']['from_qblade']:

            self.n_xy          = n_xy      = rotorse_options['n_xy'] # Number of coordinate points to describe the airfoil geometry
            self.n_Re          = n_Re      = rotorse_options['n_Re'] # Number of Reynolds, so far hard set at 1
            self.n_aoa         = n_aoa     = rotorse_options['n_aoa']# Number of angle of attacks
            self.n_tab         = n_tab     = rotorse_options['n_tab']# Number of tabulated data. For distributed aerodynamic control this could be > 1
            self.n_mat         = n_mat     = mat_init_options['n_mat']
            self.n_layers      = n_layers  = rotorse_options['n_layers']

            # Simulation set-up inputs
            self.add_input('rho',                   val=0.0, units='kg/m**3',               desc='air density')
            self.add_input('mu',                    val=0.0, units='kg/(m*s)',              desc='air dynamic viscosity')
            self.add_input('rho_water',             val=0.0, units='kg/m**3',               desc='air density_water')
            self.add_input('mu_water',              val=0.0, units='kg/(m*s)',              desc='dynamic viscosity of water')
            self.add_input('water_depth',           val=0.0, units='m',                     desc='water depth for analysis.  Values > 0 mean offshore')

            # Main file inputs
            self.add_discrete_input('rotor_orientation',val='upwind', desc='Rotor orientation, either upwind or downwind.')
            self.add_input('cone',                  val=0.0, units='deg',    desc='Cone angle of the rotor. It defines the angle between the rotor plane and the blade pitch axis. A standard machine has positive values')
            self.add_input('tilt',                  val=0.0, units='deg',    desc='Nacelle uptilt angle. A standard machine has positive values')
            self.add_input('overhang',              val=0.0, units='m',      desc='Horizontal distance from tower top to hub center')
            self.add_input('twr2shft',              val=0.0, units='m',      desc='Vertical distance from tower top plane to shaft start')
            self.add_input('yaw_mass',              val=0.0, units='kg',     desc='Mass of yaw system')
            self.add_input('above_yaw_mass',        val=0.0, units='kg',     desc='Mass of the nacelle above the yaw system')
            self.add_input('nacelle_cm',            val=np.zeros(3), units='m',      desc='Center of mass of the component in [x,y,z] for an arbitrary coordinate system')
            self.add_input('hub_system_mass',       val=0.0, units='kg',     desc='mass of hub system')
            self.add_input('hub_system_I',          val=np.zeros(6), units='kg*m**2',      desc='mass moments of Inertia of hub [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] around its center of mass in yaw-aligned c.s.')
            self.add_input('gearbox_ratio',         val=1.0,                 desc='Gearbox ratio')
            self.add_input('gearbox_efficiency',    val=1.0,                 desc='Gearbox efficiency')
            self.add_input('GenIner',               val=0.0, units='kg*m**2',desc='Moments of inertia for the generator about high speed shaft')
            self.add_input('generator_efficiency',  val=1.0,                 desc='Generator efficiency')
            self.add_input('drivetrain_spring_constant',         val=0.0,         units='N*m/rad',   desc='Moments of inertia for the generator about high speed shaft')
            self.add_input("drivetrain_damping_coefficient",    val=0.0,          units="N*m*s/rad", desc='Equivalent damping coefficient for the drivetrain system')

            # self.add_input('',val=0.0, units='',    desc='')
            # self.add_input('',val=0.0, units='',    desc='')
            # self.add_input('',val=0.0, units='',    desc='')

            # Required to carry out conversion to QBlade format
            self.add_input('hub_height',            val=0.0, units='m',     desc='Hub height')
            self.add_input('distance_tt_hub',       val=0.0, units='m',     desc='Vertical distance from tower top plane to hub flange')
            self.add_input('nacelle_I_TT',          val=np.zeros(6), units='kg*m**2',    desc='moments of Inertia for the nacelle [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] about the tower top')
            self.add_input('tower_I_base',          val=np.zeros(6), units='kg*m**2',    desc='tower moments of inertia at the tower base')
            self.add_input('tower_mass',            val=0.0, units='kg',                 desc='tower mass')
            self.add_input('tower_center_of_mass',  val=0.0, units='m',                  desc='tower center of mass elevation')
            self.add_input('r',                     val=np.zeros(n_span), units='m', desc='radial positions. r[0] should be the hub location \
                while r[-1] should be the blade tip. Any number \
                of locations can be specified between these in ascending order.')
            self.add_input('Rhub',                  val=0.0,                     units='m',     desc='dimensional radius of hub')
            self.add_input('Rtip',                  val=0.0,                     units='m',     desc='dimensional radius of tip')
            self.add_input('le_location',           val=np.zeros(n_span),                       desc='Leading-edge positions from a reference blade axis (usually blade pitch axis). Locations are normalized by the local chord length. Positive in -x direction for airfoil-aligned coordinate system')

            # Blade Aero Definition Inputs
            self.add_input('ref_axis_blade',        val=np.zeros((n_span,3)),   units='m',      desc='2D array of the coordinates (x,y,z) of the blade reference axis, defined along blade span. The coordinate system is the one of BeamDyn: it is placed at blade root with x pointing the suction side of the blade, y pointing the trailing edge and z along the blade span. A standard configuration will have negative x values (prebend), if swept positive y values, and positive z values.')
            self.add_input('chord',                 val=np.zeros(n_span),       units='m',      desc='chord at airfoil locations')
            self.add_input('theta',                 val=np.zeros(n_span),       units='deg',    desc='twist at airfoil locations')
            self.add_input('rthick',                val=np.zeros(n_span),                       desc='relative thickness of airfoil distribution')
            self.add_input('ac',                    val=np.zeros(n_span),                       desc='aerodynamic center of airfoil distribution')
            self.add_input('pitch_axis',            val=np.zeros(n_span),                       desc='1D array of the chordwise position of the pitch axis (0-LE, 1-TE), defined along blade span.')
            self.add_input('coord_xy_interp',       val=np.zeros((n_span, n_xy, 2)),            desc='2D array of the non-dimensional x and y airfoil coordinates of the airfoils interpolated along span for n_span stations. The leading edge is placed at x=0 and y=0.')
            self.add_input('airfoils_Re',           val=np.zeros((n_Re)),                       desc='Reynolds numbers of polars')
            self.add_input('airfoils_cl',           val=np.zeros((n_span, n_aoa, n_Re, n_tab)), desc='lift coefficients, spanwise')
            self.add_input('airfoils_cd',           val=np.zeros((n_span, n_aoa, n_Re, n_tab)), desc='drag coefficients, spanwise')
            self.add_input('airfoils_cm',           val=np.zeros((n_span, n_aoa, n_Re, n_tab)), desc='moment coefficients, spanwise')
            self.add_input('airfoils_aoa',          val=np.zeros((n_aoa)), units='deg', desc='angle of attack grid for polars')
            
            # CHRONO blade structural definition inputs
            self.add_input('flap_freq',             val=0.0,              units='Hz',       desc='Blade flapwise first natural frequency') 
            self.add_input('edge_freq',             val=0.0,              units='Hz',       desc='Blade edgewise first natural frequency')
            self.add_input('beam:rhoA',             val=np.zeros(n_span), units='kg/m',     desc='mass per unit length')
            self.add_input('beam:EIyy',             val=np.zeros(n_span), units='N*m**2',   desc='flatwise stiffness (bending about y-direction of airfoil aligned coordinate system)')
            self.add_input('beam:EIxx',             val=np.zeros(n_span), units='N*m**2',   desc='edgewise stiffness (bending about :ref:`x-direction of airfoil aligned coordinate system <blade_airfoil_coord>`)')
            self.add_input('beam:EA',               val=np.zeros(n_span), units='N',        desc='axial stiffness')
            self.add_input('beam:GJ',               val=np.zeros(n_span), units='N*m**2',   desc='torsional stiffness')
            # TODO self.add_input('beam:G',                val=np.zeros(n_span), units='N/m**2',   desc='shear modulus')
            self.add_input('beam:KSX',              val=np.zeros(n_span),                   desc='shear factor for force in principal bending axis x')
            self.add_input('beam:KSY',              val=np.zeros(n_span),                   desc='shear factor for force in principal bending axis y')
            self.add_input('beam:flap_iner',        val=np.zeros(n_span), units='kg/m',     desc='radius of inertia corresponding to a rotation around the elastic axis X')
            self.add_input('beam:edge_iner',        val=np.zeros(n_span), units='kg/m',     desc='radius of inertia corresponding to a rotation around the elastic axis Y')
            self.add_input('beam:x_cg',             val=np.zeros(n_span), units='m',        desc='center of mass position X (in OF referecence COS)')
            self.add_input('beam:y_cg',             val=np.zeros(n_span), units='m',        desc='center of mass position Y (in OF referecence COS)')
            self.add_input('beam:x_ec',             val=np.zeros(n_span), units='m',        desc='center of elasticity position X (in OF referecence COS)')
            self.add_input('beam:y_ec',             val=np.zeros(n_span), units='m',        desc='center of elasticity position Y(in OF referecence COS)')
            self.add_input('beam:x_sc',             val=np.zeros(n_span), units='m',        desc='center of shear position X (in OF referecence COS)')
            self.add_input('beam:y_sc',             val=np.zeros(n_span), units='m',        desc='center of shear position Y (in OF referecence COS)')
            # Bug to fix: m->deg
            self.add_input('beam:Tw_iner',          val=np.zeros(n_span), units='m',        desc='orientation (twist) of the section principal inertia axes with respect the blade reference plane') 
            self.add_input('blade_mass',            val=0.0, units='kg',                    desc='mass of one blade')
            self.add_input('blade_span_cg',         val=0.0, units='m',                     desc='spanwise blade center of gravity')
            self.add_input('blade_moment_of_inertia', val=0.0, units='kg*m**2',             desc='blade mass moment of inertia about hub')
            
            # Chrono tower structural definition inputs
            n_height_tow = modopt['WISDEM']['TowerSE']['n_height']
            self.add_input('twr_freq',              val=0.0,                                units='Hz',     desc='Tower natural frequency')
            self.add_input('twr:outer_diameter',    val=np.zeros(n_height_tow),             units='m',      desc='cylinder diameter at corresponding locations')
            self.add_input('twr:wall_thickness',    val=np.zeros(n_height_tow-1),           units='m',      desc='cylinder wall thickness at corresponding locations')
            self.add_input('twr:z',                 val=np.zeros(n_height_tow),             units='m',      desc='z-coordinates of tower and monopile used in TowerSE')
            self.add_input('twr:rhoA',              val=np.zeros(n_height_tow-1),           units='kg/m',   desc='sectional mass per unit length')
            self.add_input('twr:EIyy',              val=np.zeros(n_height_tow-1),           units='N*m**2', desc='sectional fore-aft bending stiffness per unit length')
            self.add_input('twr:EIxx',              val=np.zeros(n_height_tow-1),           units='N*m**2', desc='sectional side-side bending stiffness per unit length')
            self.add_input('twr:EA',                val=np.zeros(n_height_tow-1),           units='N',      desc='axial stiffness per unit length')
            self.add_input('twr:GJ',                val=np.zeros(n_height_tow-1),           units='N*m**2', desc='torsional stiffness per unit length')
            self.add_input('twr:G',                 val=np.zeros(n_height_tow-1),           units='Pa',      desc='shear modulus per unit length')
            self.add_input('twr:cd',                val=np.zeros(n_height_tow),             desc='drag coefficients along tower height at corresponding locations')        
            
            # More tower properties
            n_full_tow   = get_nfull(n_height_tow, nref=modopt['WISDEM']['TowerSE']['n_refine'])
            self.add_input('tower_z_full',          val=np.zeros(n_full_tow),               units='m',      desc='z-coordinates of tower and monopile used in TowerSE')
            self.add_input('tower_base_height',         val=0.0, units='m', desc='tower base height from the ground or mean sea level')
            self.add_input('transition_piece_mass', val=0.0, units='kg')
            self.add_input('transition_piece_I', val=np.zeros(3), units='kg*m**2')
            if modopt['flags']['monopile']:
                n_height_mon = modopt['WISDEM']['FixedBottomSE']['n_height']
                n_full_mon   = get_nfull(n_height_mon, nref=modopt['WISDEM']['FixedBottomSE']['n_refine'])
                self.add_input('monopile_z',                val=np.zeros(n_height_mon),     units='m',      desc='z-coordinates of tower and monopile used in TowerSE')
                self.add_input('monopile_z_full',           val=np.zeros(n_full_mon),       units='m',      desc='z-coordinates of tower and monopile used in TowerSE')
                self.add_input('monopile_outer_diameter',   val=np.zeros(n_height_mon),     units='m',      desc='cylinder diameter at corresponding locations')
                self.add_input('monopile_wall_thickness',   val=np.zeros(n_height_mon-1),   units='m')
                self.add_input('monopile_E',                val=np.zeros(n_height_mon-1),   units='Pa')
                self.add_input('monopile_G',                val=np.zeros(n_height_mon-1),   units='Pa')
                self.add_input('monopile_rho',              val=np.zeros(n_height_mon-1),   units='kg/m**3')
                self.add_input('gravity_foundation_mass',   val=0.0,                        units='kg')
                self.add_input('gravity_foundation_I',      val=np.zeros(3),                units='kg*m**2')
                monlen = max(0, n_height_mon-1)
                monlen_full = max(0, n_full_mon-1)

            # QBladeOcean Substructure floating platform inputs
            self.add_input('transition_node',               val=np.zeros(3),    units='m')
            self.add_input('platform_mass',                 val=0.0,            units='kg')
            self.add_input('platform_total_center_of_mass', val=np.zeros(3),    units='m')
            self.add_input('platform_I_total',              val=np.zeros(6),    units='kg*m**2')
            self.add_input('platform_displacement',         val=1.0,            units='m**3', desc='Volumetric platform displacement')
            self.add_input("platform_nodes",                NULL * np.ones((NNODES_MAX, 3)), units="m")
            self.add_input("platform_elem_n1",              NULL * np.ones(NELEM_MAX, dtype=np.int_))
            self.add_input("platform_elem_n2",              NULL * np.ones(NELEM_MAX, dtype=np.int_))
            self.add_discrete_input("platform_elem_memid", [0]*NELEM_MAX)

            if modopt['flags']["floating"]:
                n_floating_members = modopt["floating"]["members"]["n_members"]
                for k in range(n_floating_members):
                    n_height_mem = modopt["floating"]["members"]["n_height"][k]
                    outer_shape_k = modopt["floating"]["members"]["outer_shape"][k]
                    self.add_input(f"member{k}:joint1", np.zeros(3), units="m")
                    self.add_input(f"member{k}:joint2", np.zeros(3), units="m")
                    self.add_input(f"member{k}:Cd", np.zeros(n_height_mem))
                    self.add_input(f"member{k}:Ca", np.zeros(n_height_mem))
                    self.add_input(f"member{k}:s", np.zeros(n_height_mem))
                    self.add_input(f"member{k}:s_ghost1", 0.0)
                    self.add_input(f"member{k}:s_ghost2", 0.0)
                    if outer_shape_k == "rectangular":
                        self.add_input(f"member{k}:side_length_a", np.zeros(n_height_mem), units="m")
                        self.add_input(f"member{k}:side_length_b", np.zeros(n_height_mem), units="m")
                        self.add_input(f"member{k}:Cay", np.zeros(n_height_mem))
                        self.add_input(f"member{k}:Cdy", np.zeros(n_height_mem))
                    else:
                        self.add_input(f"member{k}:outer_diameter", np.zeros(n_height_mem), units="m")
                    self.add_input(f"member{k}:wall_thickness", np.zeros(n_height_mem-1), units="m")
            # Blade composit layup info (used for fatigue analysis)
            self.add_input('sc_ss_mats',   val=np.zeros((n_span, n_mat)),        desc="spar cap, suction side,  boolean of materials in each composite layer spanwise, passed as floats for differentiablity, used for Fatigue Analysis")
            self.add_input('sc_ps_mats',   val=np.zeros((n_span, n_mat)),        desc="spar cap, pressure side, boolean of materials in each composite layer spanwise, passed as floats for differentiablity, used for Fatigue Analysis")
            self.add_input('te_ss_mats',   val=np.zeros((n_span, n_mat)),        desc="trailing edge reinforcement, suction side,  boolean of materials in each composite layer spanwise, passed as floats for differentiablity, used for Fatigue Analysis")
            self.add_input('te_ps_mats',   val=np.zeros((n_span, n_mat)),        desc="trailing edge reinforcement, pressure side, boolean of materials in each composite layer spanwise, passed as floats for differentiablity, used for Fatigue Analysis")
            self.add_discrete_input('definition_layer', val=np.zeros(n_layers),  desc='1D array of flags identifying how layers are specified in the yaml. 1) all around (skin, paint, ) 2) offset+rotation twist+width (spar caps) 3) offset+user defined rotation+width 4) midpoint TE+width (TE reinf) 5) midpoint LE+width (LE reinf) 6) layer position fixed to other layer (core fillers) 7) start and width 8) end and width 9) start and end nd 10) web layer')

            mooropt = modopt["mooring"]
            if self.options["modeling_options"]["flags"]["mooring"]:
                n_nodes = mooropt["n_nodes"]
                n_lines = mooropt["n_lines"]
                self.add_input('mooring_MBL',                   val=np.zeros(n_lines), units='N')
                self.add_input('line_diameter',                 val=np.zeros(n_lines), units='m')
                self.add_input('line_mass_density',             val=np.zeros(n_lines), units='kg/m')
                self.add_input('line_stiffness',                val=np.zeros(n_lines), units='N')
                self.add_input('unstretched_length',            val=np.zeros(n_lines), units="m")
                self.add_input('nodes_location_full',           val=np.zeros((n_nodes, 3)), units="m") # TODO clarify where this is first used
                self.add_input('line_transverse_added_mass',    val=np.zeros(n_lines), units='kg/m')
                self.add_input('line_tangential_added_mass',    val=np.zeros(n_lines), units='kg/m')
                self.add_input('line_transverse_drag',          val=np.zeros(n_lines))
                self.add_input('line_tangential_drag',          val=np.zeros(n_lines))
                self.add_input('nodes_mass',                    val=np.zeros(n_nodes), units='kg')
                self.add_input('nodes_volume',                  val=np.zeros(n_nodes), units='m**3')
                self.add_input('nodes_added_mass',              val=np.zeros(n_nodes))
                self.add_input('nodes_drag_area',               val=np.zeros(n_nodes), units='m**2')
                self.add_discrete_input("node_names", val=[""] * n_nodes)

            # Inputs required for fatigue processing
            self.add_input('lifetime',                      val=25.0, units='yr',   desc='Turbine design lifetime')
            self.add_input('blade_sparU_wohlerexp',         val=1.0,                desc='Blade root Wohler exponent, m, in S/N curve S=A*N^-(1/m)')
            self.add_input('blade_sparU_wohlerA',           val=1.0, units="Pa",    desc='Blade root parameter, A, in S/N curve S=A*N^-(1/m)')
            self.add_input('blade_sparU_ultstress',         val=1.0, units="Pa",    desc='Blade root ultimate stress for material')
            self.add_input('blade_sparL_wohlerexp',         val=1.0,                desc='Blade root Wohler exponent, m, in S/N curve S=A*N^-(1/m)')
            self.add_input('blade_sparL_wohlerA',           val=1.0, units="Pa",    desc='Blade root parameter, A, in S/N curve S=A*N^-(1/m)')
            self.add_input('blade_sparL_ultstress',         val=1.0, units="Pa",    desc='Blade root ultimate stress for material')
            self.add_input('blade_teU_wohlerexp',           val=1.0,                desc='Blade root Wohler exponent, m, in S/N curve S=A*N^-(1/m)')
            self.add_input('blade_teU_wohlerA',             val=1.0, units="Pa",    desc='Blade root parameter, A, in S/N curve S=A*N^-(1/m)')
            self.add_input('blade_teU_ultstress',           val=1.0, units="Pa",    desc='Blade root ultimate stress for material')
            self.add_input('blade_teL_wohlerexp',           val=1.0,                desc='Blade root Wohler exponent, m, in S/N curve S=A*N^-(1/m)')
            self.add_input('blade_teL_wohlerA',             val=1.0, units="Pa",    desc='Blade root parameter, A, in S/N curve S=A*N^-(1/m)')
            self.add_input('blade_teL_ultstress',           val=1.0, units="Pa",    desc='Blade root ultimate stress for material')
            self.add_input('blade_root_sparU_load2stress',  val=np.ones(6), units="m**2",  desc='Blade root upper spar cap coefficient between axial load and stress S=C^T [Fx-z;Mx-z]')
            self.add_input('blade_root_sparL_load2stress',  val=np.ones(6), units="m**2",  desc='Blade root lower spar cap coefficient between axial load and stress S=C^T [Fx-z;Mx-z]')
            self.add_input('blade_maxc_teU_load2stress',    val=np.ones(6), units="m**2",  desc='Blade max chord upper trailing edge coefficient between axial load and stress S=C^T [Fx-z;Mx-z]')
            self.add_input('blade_maxc_teL_load2stress',    val=np.ones(6), units="m**2",  desc='Blade max chord lower trailing edge coefficient between axial load and stress S=C^T [Fx-z;Mx-z]')
            self.add_input('lss_wohlerexp',                 val=1.0,                desc='Low speed shaft Wohler exponent, m, in S/N curve S=A*N^-(1/m)')
            self.add_input('lss_wohlerA',                   val=1.0,                desc='Low speed shaft parameter, A, in S/N curve S=A*N^-(1/m)')
            self.add_input('lss_ultstress',                 val=1.0, units="Pa",    desc='Low speed shaft Ultimate stress for material')
            self.add_input('lss_axial_load2stress',         val=np.ones(6), units="m**2",  desc='Low speed shaft coefficient between axial load and stress S=C^T [Fx-z;Mx-z]')
            self.add_input('lss_shear_load2stress',         val=np.ones(6), units="m**2",  desc='Low speed shaft coefficient between shear load and stress S=C^T [Fx-z;Mx-z]')
            self.add_input('tower_wohlerexp',               val=np.ones(n_height_tow-1),   desc='Tower Wohler exponent, m, in S/N curve S=A*N^-(1/m)')
            self.add_input('tower_wohlerA',                 val=np.ones(n_height_tow-1),   desc='Tower parameter, A, in S/N curve S=A*N^-(1/m)')
            self.add_input('tower_ultstress',               val=np.ones(n_height_tow-1),        units="Pa",    desc='Tower ultimate stress for material')
            self.add_input('tower_axial_load2stress',       val=np.ones([n_height_tow-1,6]),    units="m**2",  desc='Tower coefficient between axial load and stress S=C^T [Fx-z;Mx-z]')
            self.add_input('tower_shear_load2stress',       val=np.ones([n_height_tow-1,6]),    units="m**2",  desc='Tower coefficient between shear load and stress S=C^T [Fx-z;Mx-z]')
           
            if modopt['flags']['monopile']:
                self.add_input('monopile_wohlerexp',            val=np.ones(monlen),                               desc='Tower Wohler exponent, m, in S/N curve S=A*N^-(1/m)')
                self.add_input('monopile_wohlerA',              val=np.ones(monlen),                               desc='Tower parameter, A, in S/N curve S=A*N^-(1/m)')
                self.add_input('monopile_ultstress',            val=np.ones(monlen),                units="Pa",    desc='Tower ultimate stress for material')
                self.add_input('monopile_axial_load2stress',    val=np.ones([monlen,6]),            units="m**2",  desc='Tower coefficient between axial load and stress S=C^T [Fx-z;Mx-z]')
                self.add_input('monopile_shear_load2stress',    val=np.ones([monlen,6]),            units="m**2",  desc='Tower coefficient between shear load and stress S=C^T [Fx-z;Mx-z]')
        
            # environment inputs
            self.add_input('Hsig_wave',     val=0.0, units='m', desc='Significant wave height of incident waves')
            self.add_input('Tsig_wave',     val=0.0, units='s', desc='Peak-spectral period of incident waves')
            self.add_input('beta_wave',    val=0.0, units='deg', desc='Incident wave propagation heading direction')   #TO DO: no connection in glue code. Look at OpnFAST implementation - connection commented there

            # Initial conditions
            self.add_input('U',             val=np.zeros(n_pc), units='m/s', desc='wind speeds')
            self.add_input('Omega',         val=np.zeros(n_pc), units='rpm', desc='rotation speeds to run')
            self.add_input('pitch',         val=np.zeros(n_pc), units='deg', desc='pitch angles to run')
            self.add_input("Ct_aero",       val=np.zeros(n_pc), desc="rotor aerodynamic thrust coefficient")

        if modopt['QBlade']['simulation']['DLCGenerator']:
            n_ws = np.max([1,modopt['DLC_driver']['n_ws_aep']])
        else:
            n_ws = 1
        
        # QBlade options
        QBmgmt = modopt['General']['qblade_configuration']
        self.model_only = QBmgmt['model_only']
        QBLADE_directory_base = QBmgmt['QB_run_dir']
        # If the path is relative, make it an absolute path to current working directory
        if not os.path.isabs(QBLADE_directory_base):
            QBLADE_directory_base = os.path.join(os.getcwd(), QBLADE_directory_base)
        # Flag to clear QBlade run folder. Use it only if disk space is an issue
        self.clean_QBLADE_directory = False
        self.QBLADE_InputFile = QBmgmt['QB_run_mod']
        self.QBLADE_runDirectory = QBLADE_directory_base
        self.QBLADE_namingOut = self.QBLADE_InputFile
        
        if modopt['QBlade']['simulation']['DLCGenerator'] or modopt['QBlade']['simulation']['WNDTYPE']== 1:
            self.wind_directory = os.path.join(self.QBLADE_runDirectory, 'wind')
            if not os.path.exists(self.wind_directory):
                os.makedirs(self.wind_directory, exist_ok=True) 

        if self.qb_inumber == 0 and os.path.isfile(os.path.join(self.QBLADE_runDirectory,"qblade_run_failure_log.yaml")):
            os.remove(os.path.join(self.QBLADE_runDirectory,"qblade_run_failure_log.yaml"))
            
        self.turbsim_exe = shutil.which('turbsim')

        # Outpus

        # Rotor power outputs
        self.add_output('V_out',        val=np.zeros(n_ws),   units='m/s',    desc='wind speed vector from the OF simulations')
        self.add_output('P_out',        val=np.zeros(n_ws),   units='W',      desc='rotor electrical power')
        self.add_output('Cp_out',       val=np.zeros(n_ws),                   desc='rotor aero power coefficient')
        self.add_output('Ct_out',       val=np.zeros(n_ws),                   desc='rotor aero thrust coefficient')
        self.add_output('Omega_out',    val=np.zeros(n_ws),   units='rpm',    desc='rotation speeds to run')
        self.add_output('pitch_out',    val=np.zeros(n_ws),   units='deg',    desc='pitch angles to run')
        self.add_output('AEP',          val=0.0,              units='kW*h',   desc='annual energy production reconstructed from the openfast simulations')


        # Control outputs
        self.add_output('rotor_overspeed',      val=0.0,                                    desc='Maximum percent overspeed of the rotor during all OpenFAST simulations')  # is this over a set of sims?
        self.add_output('max_nac_accel',        val=0.0,                    units='m/s**2', desc='Maximum nacelle acceleration magnitude all OpenFAST simulations')  # is this over a set of sims?
        self.add_output('avg_pitch_travel',     val=0.0,                    units='deg/s',  desc='Average pitch travel')  # is this over a set of sims?
        self.add_output('pitch_duty_cycle',     val=0.0,                    units='deg/s',  desc='Average pitch travel')  # is this over a set of sims?
        self.add_output('max_pitch_rate_sim',   val=0.0,                    units='deg/s',  desc='Maximum pitch command rate over all simulations') # is this over a set of sims?

        # Blade related outputs
        self.add_output('max_TipDxc',           val=0.0,                    units='m',      desc='Maximum of channel TipDxc, i.e. out of plane tip deflection. For upwind rotors, the max value is tower the tower')
        self.add_output('blade_maxTD_Mx',       val=np.zeros(n_span),       units='kN*m',   desc='distributed moment around blade-aligned x-axis corresponding to maximum blade tip deflection')
        self.add_output('blade_maxTD_My',       val=np.zeros(n_span),       units='kN*m',   desc='distributed moment around blade-aligned y-axis corresponding to maximum blade tip deflection')
        self.add_output('blade_maxTD_Fz',       val=np.zeros(n_span),       units='kN',     desc='distributed force in blade-aligned z-direction corresponding to maximum blade tip deflection')
        self.add_output('max_RootMyb',          val=0.0,                    units='kN*m',   desc='Maximum of the signals RootMyb1, RootMyb2, ... across all n blades representing the maximum blade root flapwise moment')
        self.add_output('max_RootMyc',          val=0.0,                    units='kN*m',   desc='Maximum of the signals RootMyb1, RootMyb2, ... across all n blades representing the maximum blade root out of plane moment')
        self.add_output('max_RootMzb',          val=0.0,                    units='kN*m',   desc='Maximum of the signals RootMzb1, RootMzb2, ... across all n blades representing the maximum blade root torsional moment')
        self.add_output('DEL_RootMyb',          val=0.0,                    units='kN*m',   desc='damage equivalent load of blade root flap bending moment in out-of-plane direction')
        self.add_output('DEL_RootMxb',          val=0.0,                    units='kN*m',   desc='damage equivalent load of blade root edge bending moment in out-of-plane direction')
        self.add_output('DEL_RootMzb',          val=0.0,                    units='kN*m',   desc='damage equivalent load of blade root tors bending moment in out-of-plane direction')
        self.add_output('max_aoa',              val=np.zeros(n_span),       units='deg',    desc='maxima of the angles of attack distributed along blade span')
        self.add_output('std_aoa',              val=np.zeros(n_span),       units='deg',    desc='standard deviation of the angles of attack distributed along blade span')
        self.add_output('mean_aoa',             val=np.zeros(n_span),       units='deg',    desc='mean of the angles of attack distributed along blade span')
        
        # Hub outputs
        self.add_output('hub_Fxyz',             val=np.zeros(3),    	    units='kN',     desc = 'Maximum hub forces in the non rotating frame')
        self.add_output('hub_Mxyz',             val=np.zeros(3),    	    units='kN*m',   desc = 'Maximum hub moments in the non rotating frame')
        self.add_output('AeroThrust',           val=0.0,    	            units='kN',     desc = 'Maximum aerodynamic thrust')
        self.add_output('max_AeroThrust_ratio', val=0.0,    	                            desc = 'ratio of maximum aerodynamic thrust to maximum allowable aerodynamic thrust')

        # Tower related outputs
        self.add_output('max_TwrBsMyt',         val=0.0,                    units='kN*m',   desc='maximum of L2-norm of tower base moment around x,y,z') #'maximum of tower base bending moment in fore-aft direction')
        self.add_output('max_TwrBsMyt_ratio',   val=0.0,                                    desc='ratio of maximum of tower base bending moment in fore-aft direction to maximum allowable bending moment')
        self.add_output('DEL_TwrBsMyt',         val=0.0,                    units='kN*m',   desc='damage equivalent load of L2-norm of tower base moment around x,y,z') # 'damage equivalent load of tower base bending moment in fore-aft direction')
        self.add_output('DEL_TwrBsMyt_ratio',   val=0.0,                                    desc='ratio of damage equivalent load of tower base bending moment in fore-aft direction to maximum allowable bending moment')
        self.add_output('max_XtbMom',         val=0.0,                                    desc='maximum of tower base bending moment in side-side direction')
        self.add_output('max_YtbMom',         val=0.0,                                    desc='maximum of tower base bending moment in fore-aft direction')
        self.add_output('max_ZtbMom',         val=0.0,                                    desc='maximum of tower base bending moment in torsion')
        self.add_output('DEL_XtbMom',         val=0.0,                                    desc='damage equivalent load of tower base bending moment in side-side direction')
        self.add_output('DEL_YtbMom',         val=0.0,                                    desc='damage equivalent load of tower base bending moment in fore-aft direction')
        self.add_output('DEL_ZtbMom',         val=0.0,                                    desc='damage equivalent load of tower base bending moment in torsion')
        self.add_output('DEL_XtbMom_ratio',   val=0.0,                                    desc='ratio of damage equivalent load of tower base bending moment in side-side direction to maximum allowable bending moment')
        self.add_output('DEL_YtbMom_ratio',   val=0.0,                                    desc='ratio of damage equivalent load of tower base bending moment in fore-aft direction to maximum allowable bending moment')
        self.add_output('DEL_ZtbMom_ratio',   val=0.0,                                    desc='ratio of damage equivalent load of tower base bending moment in torsion to maximum allowable bending moment')

        # Tower outputs 
        if not self.options['modeling_options']['QBlade']['from_qblade']:
            self.add_output('tower_maxMy_Fx',       val=np.zeros(n_full_tow-1), units='kN',     desc='distributed force in tower-aligned x-direction corresponding to maximum fore-aft moment at tower base')
            self.add_output('tower_maxMy_Fy',       val=np.zeros(n_full_tow-1), units='kN',     desc='distributed force in tower-aligned y-direction corresponding to maximum fore-aft moment at tower base')
            self.add_output('tower_maxMy_Fz',       val=np.zeros(n_full_tow-1), units='kN',     desc='distributed force in tower-aligned z-direction corresponding to maximum fore-aft moment at tower base')
            self.add_output('tower_maxMy_Mx',       val=np.zeros(n_full_tow-1), units='kN*m',   desc='distributed moment around tower-aligned x-axis corresponding to maximum fore-aft moment at tower base')
            self.add_output('tower_maxMy_My',       val=np.zeros(n_full_tow-1), units='kN*m',   desc='distributed moment around tower-aligned x-axis corresponding to maximum fore-aft moment at tower base')
            self.add_output('tower_maxMy_Mz',       val=np.zeros(n_full_tow-1), units='kN*m',   desc='distributed moment around tower-aligned x-axis corresponding to maximum fore-aft moment at tower base')

             # Monopile outputs
            if modopt['flags']['monopile']:
                self.add_output('max_M1N1MKye',      val=0.0,                   units='kN*m',   desc='maximum of My moment of member 1 at node 1 (base of the monopile)')
                self.add_output('monopile_maxMy_Fx', val=np.zeros(monlen_full), units='kN',     desc='distributed force in monopile-aligned x-direction corresponding to max_M1N1MKye')
                self.add_output('monopile_maxMy_Fy', val=np.zeros(monlen_full), units='kN',     desc='distributed force in monopile-aligned y-direction corresponding to max_M1N1MKye')
                self.add_output('monopile_maxMy_Fz', val=np.zeros(monlen_full), units='kN',     desc='distributed force in monopile-aligned z-direction corresponding to max_M1N1MKye')
                self.add_output('monopile_maxMy_Mx', val=np.zeros(monlen_full), units='kN*m',   desc='distributed moment around tower-aligned x-axis corresponding to max_M1N1MKye')
                self.add_output('monopile_maxMy_My', val=np.zeros(monlen_full), units='kN*m',   desc='distributed moment around tower-aligned x-axis corresponding to max_M1N1MKye')
                self.add_output('monopile_maxMy_Mz', val=np.zeros(monlen_full), units='kN*m',   desc='distributed moment around tower-aligned x-axis corresponding to max_M1N1MKye')

        # Floating outputs
        self.add_output('Max_PtfmPitch',        val=0.0,                                    desc='Maximum absolute platform pitch angle over a set of QBlade simulations')
        self.add_output('Max_PtfmRoll',         val=0.0,                                    desc='Maximum absolute platform roll angle over a set of QBlade simulations')
        self.add_output('Std_PtfmPitch',        val=0.0,                    units='deg',    desc='standard deviation of platform pitch angle')
        self.add_output('Max_Offset',           val=0.0,                    units='m',      desc='Maximum distance in surge/sway direction')
        self.add_output('Mean_PtfmPitch',       val=0.0,                                    desc='Maximum of mean platform pitch angles over a set of QBlade simulations')

        # Mooring line outputs
        if modopt["flags"]["mooring"]:
            self.add_output("Max_MoorLineTension", val=np.zeros(self.n_mooring_lines), units="N", desc="Maximum tension in each mooring line")
            self.add_output("moor_axial_load_ratio", val=np.zeros(self.n_mooring_lines), desc="ULS axial load utilization of each mooring line")
            self.add_output(
                "constr_mooring_length_at_max_surge",
                val=np.zeros(self.n_mooring_lines),
                desc=("Ratio of unstretched mooring-line length to its straight-line "
                      "anchor-to-fairlead distance at the maximum simulated positive surge."),
            )
            if self.mooring_fatigue_active:
                fatigue_shape = (self.n_mooring_lines, len(self.mooring_fatigue_stations))
                self.add_output("mooring_fatigue_load_sum", val=np.zeros(fatigue_shape), desc="Annual probability-weighted sum of rainflow tension ranges raised to tn_m; frozen load-side fatigue quantity.")
                self.add_output("mooring_fatigue_damage", val=np.zeros(fatigue_shape), desc="Lifetime Miner damage for each mooring line and sensor station.")
                self.add_output("mooring_fatigue_constr", val=np.zeros(fatigue_shape), desc="DFF times lifetime mooring fatigue damage.")
                self.add_discrete_output("mooring_fatigue_damage_per_case", val=np.zeros(fatigue_shape + (0,)))
                self.add_discrete_output("mooring_fatigue_case_ids", val=np.zeros(0, dtype=int))
                self.add_discrete_output("mooring_fatigue_probabilities", val=np.zeros(0))


            
        # Fatigue output
        self.add_output('damage_blade_root_sparU',  val=0.0, desc="Miner's rule cumulative damage to upper spar cap at blade root")
        self.add_output('damage_blade_root_sparL',  val=0.0, desc="Miner's rule cumulative damage to lower spar cap at blade root")
        self.add_output('damage_blade_maxc_teU',    val=0.0, desc="Miner's rule cumulative damage to upper trailing edge at blade max chord")
        self.add_output('damage_blade_maxc_teL',    val=0.0, desc="Miner's rule cumulative damage to lower trailing edge at blade max chord")
        self.add_output('damage_lss',               val=0.0, desc="Miner's rule cumulative damage to low speed shaft at hub attachment")
        self.add_output('damage_tower_base',        val=0.0, desc="Miner's rule cumulative damage at tower base")
        self.add_output('damage_monopile_base',     val=0.0, desc="Miner's rule cumulative damage at monopile base")

        # Simulation output
        self.add_output('qblade_failed',             val=0.0, desc="Numerical value for whether any qblade runs failed. 0 if false, 2 if true")

        self.add_discrete_output('ts_out_dir', val={})

        self.add_discrete_output('tower_fatigue_ts_dir',          val="")
        self.add_discrete_output('tower_fatigue_case_names',      val=())
        self.add_discrete_output('tower_fatigue_case_probability', val=())
        self.add_discrete_output('tower_fatigue_case_files',      val=())
        self.add_discrete_output('tower_fatigue_load_channels',   val=())

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        print("############################################################")
        print(f"The WEIS-QBlade component with version number: {__version__} is called")
        print("############################################################")

        modopt_top = self.options['modeling_options']
        # Fixed-load freeze: return the previously computed outputs without running QBlade.
        # Only active when modeling_options['QBlade']['freeze_loads'] is True AND the outer
        # loop script has set self.freeze_mode = True after a successful QBlade evaluation.
        # qb_inumber is intentionally NOT incremented so directory naming stays consistent.
        if modopt_top['QBlade']['freeze_loads'] and self.freeze_mode and self._frozen_outputs:
            print("[QBLADELoadCases] freeze_loads is active — returning frozen loads, skipping QBlade")
            for name, val in self._frozen_outputs.items():
                outputs[name] = val
            
            # Frozen QBlade load effects, current mooring resistance.
            if (modopt_top["flags"]["mooring"] and not modopt_top["QBlade"]["from_qblade"]):
                outputs = self._update_mooring_constraints(inputs, outputs, discrete_outputs)      
                
            if modopt_top.get("TowerFatigue", {}).get("flag", False):
                if self._frozen_tower_fatigue_metadata is None:
                    raise ValueError(
                        "freeze_loads is active with TowerFatigue.flag=True, but no tower "
                        "fatigue metadata snapshot exists. A fresh QBlade evaluation must "
                        "complete before freeze_loads can be used with TowerFatigue."
                    )
                for k, v in self._frozen_tower_fatigue_metadata.items():
                    discrete_outputs[k] = copy.deepcopy(v)
            return

        cache = self.options['cache']

        # This block is used to skip the QBlade run if the cache is enabled and the current iteration has been cached
        # It will load the constraints, DVs and merit figures from the cached sql file and write them to the outputs
        # This is useful for resuming optimizations that crashed for hardware or other reasons and allows to workaround with wall time limits
        if cache is not None and self.qb_inumber < len(cache):
                cached_outputs = cache[self.qb_inumber]
                print(f"Loading cached result for iteration {self.qb_inumber}")
                prefix = 'aeroelastic_qblade.'
                for name in outputs:
                    full_key = prefix + name
                    if full_key in cached_outputs:
                        outputs[name] = cached_outputs[full_key] # overgive all outputs from this component that were previously calculated
                self.qb_inumber += 1
                # skip QBlade run for this iteration

                modopt = self.options['modeling_options']
                sys.stdout.flush() 
                qb_vt = self.init_QBlade_model()

                # if not modopt['QBlade']['from_qblade']:
                    # qb_vt = self.update_QBLADE_model(qb_vt, inputs, discrete_inputs)
                
                return  
        
        modopt = self.options['modeling_options']
        sys.stdout.flush() 
        qb_vt = self.init_QBlade_model()
        
        if not modopt['QBlade']['from_qblade']:
            qb_vt = self.update_QBLADE_model(qb_vt, inputs, discrete_inputs)
        

        if self.model_only == True:
            # Write input QB files, but do not run QB
            self.write_QBLADE(qb_vt, inputs, discrete_inputs)
        else:
            # Write input QB files and run QB
            if not qb_vt['QSim']['DLCGenerator']:
                self.write_QBLADE(qb_vt, inputs, discrete_inputs)
            summary_stats, extreme_table, DELs, Damage, chan_time, dlc_generator = self.run_QBLADE(inputs, discrete_inputs, qb_vt)
            # post process results
            self.post_process(summary_stats, extreme_table, DELs, Damage, chan_time, inputs, outputs, discrete_inputs, dlc_generator, discrete_outputs)

            self.qb_inumber += 1

    def _select_dlc_cases(self, dlc_generator):
        """Select tower-fatigue, mooring-fatigue, and ULS case populations.

        Tower fatigue uses eligible Custom cases. Mooring fatigue uses those
        cases when present, otherwise IEC cases with Weibull weights.
        Explicit U cases join the legacy ULS population; F cases are excluded.
        Without the flag, non-Custom cases take ULS precedence. Selection uses
        configured cases, never on which simulations happened to succeed.
        """
        if dlc_generator is None:
            if self.tower_fatigue_active:
                raise ValueError("Tower fatigue requires Custom DLC cases.")
            if self.mooring_fatigue_active:
                raise ValueError("Mooring fatigue requires DLCGenerator cases.")

            self._fatigue_case_ids = ()
            self._mooring_fatigue_case_ids = ()
            self._mooring_fatigue_uses_custom_cases = False
            self._uls_case_ids = ()
            return

        labels = tuple(str(case.label) for case in dlc_generator.cases)
        self._fatigue_case_ids = tuple(i for i, case in enumerate(dlc_generator.cases) if case.label == 'Custom' and getattr(case, 'analysis_type', '') != 'U')
        self._mooring_fatigue_case_ids = (
            self._fatigue_case_ids if self._fatigue_case_ids else tuple(i for i, case in enumerate(dlc_generator.cases) if case.label != 'Custom')
        )
        self._mooring_fatigue_uses_custom_cases = bool(self._fatigue_case_ids)
        self._uls_case_ids = select_uls_case_ids(labels, analysis_types=[getattr(case, 'analysis_type', '') for case in dlc_generator.cases])

        if self.tower_fatigue_active and not self._fatigue_case_ids:
            raise ValueError("Tower fatigue requires at least one Custom DLC eligible for fatigue (analysis_type: F or omitted).")
        if self.mooring_fatigue_active and not self._mooring_fatigue_case_ids:
            raise ValueError("Mooring fatigue requires at least one eligible DLC case (Custom with analysis_type F or omitted, or an IEC DLC such as 1.1 or 1.6).")

        # Custom probabilities are also consumed by the generic DEL/damage
        # and, when applicable, AEP post-processing. Validate every Custom
        # probability without modifying or normalizing the supplied weights.
        for case_id in self._fatigue_case_ids:
            probability = float(dlc_generator.cases[case_id].probability)

            if not np.isfinite(probability) or probability < 0.0:
                raise ValueError(f"Custom DLC case {case_id} probability must be finite and non-negative; got {probability!r}.")

    @staticmethod
    def _mooring_fatigue_probabilities(dlc_generator, case_ids, use_custom_probabilities, turbine_class):
        """Return fatigue weights without modifying the generated DLC cases.

        Custom DLCs provide their own joint-state probabilities.  When no
        Custom cases exist, each IEC case is weighted with the Weibull PDF at
        its URef.  Repeated stochastic seeds for the same wind/wave heading
        share that weight equally.  The weights intentionally are not
        normalized: simulations over a partial wind-speed range represent
        only that portion of the lifetime wind distribution.
        """
        case_ids = tuple(case_ids)
        if not case_ids:
            raise ValueError("Mooring fatigue requires at least one DLC case.")

        if use_custom_probabilities:
            probabilities = np.asarray(
                [dlc_generator.cases[case_id].probability for case_id in case_ids], dtype=float
            )
            if np.any(~np.isfinite(probabilities)) or np.any(probabilities < 0.0):
                raise ValueError("Custom mooring-fatigue probabilities must be finite and non-negative.")
            return probabilities

        groups = {}
        for case_id in case_ids:
            case = dlc_generator.cases[case_id]
            wind_speed = float(case.URef)
            wave_heading = float(case.wave_heading)
            if not np.isfinite(wind_speed) or wind_speed < 0.0 or not np.isfinite(wave_heading):
                raise ValueError(f"Invalid URef or wave_heading for mooring-fatigue DLC case {case_id}.")
            groups.setdefault((wind_speed, wave_heading), []).append(case_id)

        pp = PowerProduction(turbine_class)
        probability_by_case = {}
        for (wind_speed, _), grouped_case_ids in groups.items():
            wind_probability = float(pp.prob_WindDist(wind_speed, disttype="pdf"))
            if not np.isfinite(wind_probability) or wind_probability < 0.0:
                raise RuntimeError(f"Invalid Weibull probability for mooring-fatigue wind speed {wind_speed}.")
            per_seed_probability = wind_probability / len(grouped_case_ids)
            probability_by_case.update({case_id: per_seed_probability for case_id in grouped_case_ids})

        return np.asarray([probability_by_case[case_id] for case_id in case_ids], dtype=float)

              
    def _register_qblade_cases(self, case_names):
        """Register the full QBlade case name against its global case ID."""
        if not case_names or len(set(case_names)) != len(case_names):
            raise ValueError("QBlade case names must be non-empty and unique.")
        self._qblade_case_name_to_id = {str(case_name): case_id for case_id, case_name in enumerate(case_names)}

    def _qblade_case_id(self, label):
        """Resolve a .sim/.out/.outb/result label to the global QBlade case ID."""
        name = str(label).replace("\\", "/").rsplit("/", 1)[-1]
        if name.endswith(".sim"):
            name = name[:-4]
        else:
            for suffix in (".outb", ".out"):
                if name.endswith(suffix):
                    name = name[:-len(suffix)]
                    break
            if name.endswith("_completed"):
                name = name[:-10]

        if name not in self._qblade_case_name_to_id:
            raise RuntimeError(f"Unknown QBlade case {label!r}; cannot associate it with a global DLC ID.")
        return self._qblade_case_name_to_id[name]

    def _timeseries_case_row_map(self, chan_time, n_cases, failed_sim_ids):
        """Map global case IDs to rows in chan_time using wrapper result names."""
        if len(self._qblade_result_names) != len(chan_time):
            raise RuntimeError(f"QBlade time-series/name count mismatch: names={len(self._qblade_result_names)}, time_series={len(chan_time)}.")

        case_ids = [self._qblade_case_id(name) for name in self._qblade_result_names]
        if len(set(case_ids)) != len(case_ids):
            raise RuntimeError(f"Duplicated QBlade time-series case IDs: {case_ids}")
        invalid = [case_id for case_id in case_ids if case_id < 0 or case_id >= n_cases]
        if invalid:
            raise RuntimeError(f"QBlade time-series case IDs outside [0, {n_cases - 1}]: {invalid}")

        failed_set = set(int(case_id) for case_id in (failed_sim_ids or []))
        returned_failed = sorted(failed_set.intersection(case_ids))
        if returned_failed:
            raise RuntimeError(f"QBlade returned time series for cases marked failed: {returned_failed}.")

        return {case_id: row_position for row_position, case_id in enumerate(case_ids)}

    def _prepare_uls_results(self, summary_stats, extreme_table, dlc_generator, failed_sim_ids, mooring=False):
        """Select ULS views for structural loads, honoring explicit Custom analysis types."""
        flags = self.options["modeling_options"]["flags"]
        explicit_analysis = dlc_generator is not None and any(getattr(case, 'analysis_type', '') for case in dlc_generator.cases)
        if (dlc_generator is None or self.qb_vt["Turbine"]["NOSTRUCTURE"] or not (explicit_analysis or flags.get("tower", False) or flags.get("mooring", False))):
            return summary_stats, extreme_table

        self._select_dlc_cases(dlc_generator)
        if mooring:
            labels = [case.label for case in dlc_generator.cases]
            case_ids = select_uls_case_ids(
                labels, self.mooring_fatigue_constraint_options.get("uls_dlc", []), [getattr(case, 'analysis_type', '') for case in dlc_generator.cases]
            )
        else:
            case_ids = self._uls_case_ids
        case_to_row = self._result_case_row_map(summary_stats, dlc_generator.n_cases, failed_sim_ids, "summary statistics table")

        missing_uls = [case_id for case_id in case_ids if case_id not in case_to_row]
        if missing_uls:
            logger.warning(f"Skipping failed/missing ULS QBlade cases: {missing_uls}.")

        rows = [case_to_row[case_id] for case_id in case_ids if case_id in case_to_row]
        if not rows and case_ids:
            raise RuntimeError("No QBlade cases are available for tower/mooring ULS evaluation.")
        if not case_ids: logger.warning('No DLC cases are selected for ULS; ultimate-load post-processing is skipped.')
        if any(len(events) != len(summary_stats) for events in extreme_table.values()):
            raise RuntimeError("QBlade extreme events are not aligned with summary statistics.")

        uls_summary_stats = summary_stats.iloc[rows].copy()
        uls_extreme_table = {channel: [events[row] for row in rows] for channel, events in extreme_table.items()}
        
        return uls_summary_stats, uls_extreme_table

    def _coerce_hydro_pair(self, raw_value, field_name, member_name):
        if isinstance(raw_value, np.ndarray):
            values = raw_value.flatten().tolist()
        elif isinstance(raw_value, (list, tuple)):
            values = list(raw_value)
        else:
            values = [raw_value]

        if len(values) == 0:
            raise ValueError(f"QBladeOcean: {field_name}[{member_name}] is empty. Expected scalar or list with one/two entries.")

        try:
            values = [float(v) for v in values]
        except Exception as exc:
            raise ValueError(
                f"QBladeOcean: {field_name}[{member_name}] contains non-numeric entries: {values}"
            ) from exc

        if len(values) > 2:
            logger.warning(
                f"QBladeOcean: {field_name}[{member_name}] has {len(values)} values. Using the first two only."
            )

        if len(values) == 1:
            return [values[0], values[0]]

        return [values[0], values[1]]

    def _normalize_qblade_ocean_hydro_coefficients(self, qb_vt, modopt):
        qbo = qb_vt.get('QBladeOcean', {})
        if not qbo.get('override_morison_coefficients', False):
            return

        is_floating = modopt['flags']['floating']
        if is_floating:
            member_names = list(modopt['floating']['members']['name'])
        else:
            member_names = ['monopile']

        required_fields = ('HydroCdN', 'HydroCaN')
        optional_fields = ('HydroCpN', 'HydroCdNy', 'HydroCaNy', 'HydroCpNy', 'HydroCdA', 'HydroCaA', 'HydroCpA')

        for field_name in required_fields + optional_fields:
            raw_value = qbo.get(field_name, {})
            normalized = {}

            if isinstance(raw_value, dict):
                field_map = dict(raw_value)
                if not is_floating and 'monopile' not in field_map and len(field_map) == 1:
                    legacy_key = next(iter(field_map.keys()))
                    logger.warning(
                        f"QBladeOcean: remapping {field_name} key '{legacy_key}' to 'monopile' for fixed-bottom cases."
                    )
                    field_map = {'monopile': field_map[legacy_key]}

                missing = [name for name in member_names if name not in field_map]
                if field_name in required_fields and missing:
                    raise ValueError(
                        f"QBladeOcean: missing {field_name} entries for members {missing}. "
                        f"Expected keys: {member_names}"
                    )

                for name in member_names:
                    if name in field_map:
                        normalized[name] = self._coerce_hydro_pair(field_map[name], field_name, name)
                    else:
                        normalized[name] = [0.0, 0.0]
            else:
                logger.warning(
                    f"QBladeOcean: legacy scalar/list format for {field_name} is deprecated. "
                    "Please switch to {member_name: [start, end]}. Auto-converting for now."
                )
                legacy_pair = self._coerce_hydro_pair(raw_value, field_name, 'legacy')
                for name in member_names:
                    normalized[name] = legacy_pair.copy()

            qbo[field_name] = normalized

        qb_vt['QBladeOcean'] = qbo

    def _set_substructure_mass(self, qbo, platform_mass):
        """Use a user-specified QBladeOcean mass matrix when SUB_MASS1 is set."""
        if 'SUB_MASS1' not in qbo:
            # Preserve the established WEIS/WISDEM-derived diagonal mass matrix.
            qbo['SUB_MASS'] = float(platform_mass)
            return

        default_row = [0.0] * 6
        missing_rows = [f'SUB_MASS{i}' for i in range(2, 7) if f'SUB_MASS{i}' not in qbo]
        if missing_rows:
            logger.warning(
                "QBladeOcean: SUB_MASS1 was provided but %s %s missing. "
                "Using the default row [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for %s.",
                ', '.join(missing_rows),
                'is' if len(missing_rows) == 1 else 'are',
                ', '.join(missing_rows),
            )

        qbo['SUB_MASS'] = np.vstack(
            [qbo.get(f'SUB_MASS{i}', default_row) for i in range(1, 7)]
        )

    def update_QBLADE_model(self, qb_vt, inputs, discrete_inputs):
        modopt = self.options['modeling_options']
        precision = int(5) # Number of decimal places to round to

        if modopt['flags']['offshore'] and qb_vt['QBladeOcean'].get('override_morison_coefficients', False):
            self._normalize_qblade_ocean_hydro_coefficients(qb_vt, modopt)

        if modopt['flags']['offshore']:
            # qb_vt['QSim']['ISOFFSHORE'] = 0 # Use QBladeOcean if not set in modeling inputs TODO: should be 1 once testing is done
            qb_vt['QSim']['WATERDEPTH'] = float(inputs['water_depth'])
        qb_vt['QSim']['DENSITYAIR'] = float(inputs['rho'])
        qb_vt['QSim']['VISCOSITYAIR'] = inputs['mu'][0] / inputs['rho'][0]
        qb_vt['QSim']['DENSITYWATER'] = float(inputs['rho_water'])
        qb_vt['QSim']['VISCOSITYWATER'] = inputs['mu_water'][0] /inputs['rho_water'][0]  
        
        # if DLCGenerator is true, NUMT
        if qb_vt['QSim']['TMax'] > 0:
            qb_vt['QSim']['NUMTIMESTEPS'] = int(qb_vt['QSim']['TMax'] / qb_vt['QSim']['TIMESTEP'])

        twr_top_height = float(inputs['hub_height'][0]) - float(inputs['distance_tt_hub'][0])
        tower_base_height = max(float(inputs['tower_base_height']), float(inputs["platform_total_center_of_mass"][2]))

        qb_vt['Main']['TurbineName'] = modopt['General']['qblade_configuration']['QB_run_mod']        
        # if discrete_inputs['rotor_orientation'] == 'upwind':
        #     k = -1.
        # else:
        #     k = 1
        qb_vt['Main']['PreCone']        = round(inputs['cone'][0], precision) 
        qb_vt['Main']['ShftTilt']       = round(inputs['tilt'][0], precision)
        qb_vt['Main']['OverHang']       = round(inputs['overhang'][0], precision)
        qb_vt['Main']['Twr2Shft']       = round(float(inputs['hub_height']) - twr_top_height - abs(qb_vt['Main']['OverHang'])*np.sin(np.deg2rad(inputs['tilt'][0])), precision)
        
        qb_vt['Main']['YawBrMass']      = round(inputs['yaw_mass'][0], precision)
        qb_vt['Main']['NacMass']        = round(inputs['above_yaw_mass'][0], precision)
        qb_vt['Main']['NacCMx']         = round(inputs['nacelle_cm'][0], precision)
        qb_vt['Main']['NacCMy']         = round(inputs['nacelle_cm'][1], precision)
        qb_vt['Main']['NacCMz']         = round(inputs['nacelle_cm'][2], precision)
        tower_yaw_inertia = 0.0 if qb_vt['Tower']['lumped_tower_inertia'] else inputs['tower_I_base'][2]/3.0
        qb_vt['Main']['NacYIner']       = round(inputs['nacelle_I_TT'][2] + tower_yaw_inertia, precision)
        qb_vt['Main']['HubMass']        = round(inputs['hub_system_mass'][0], precision)
        qb_vt['Main']['HubIner']        = round(inputs['hub_system_I'][0], precision)

        qb_vt['Main']['GBRATIO']        = round(inputs['gearbox_ratio'][0], precision)
        qb_vt['Main']['GBOXEFF']        = round(inputs['gearbox_efficiency'][0], precision)
        qb_vt['Main']['GENEFF']         = round(float(inputs['generator_efficiency']/inputs['gearbox_efficiency']), precision)

        qb_vt['Main']['GENINER']        = round(float(inputs['GenIner']), precision)
        qb_vt['Main']['DTTORSPR']       = round(float(inputs['drivetrain_spring_constant']), precision)
        qb_vt['Main']['DTTORDMP']       = round(float(inputs['drivetrain_damping_coefficient']), precision)

        qb_vt['Main']['NUMBLD']         = self.n_blades
        qb_vt['Main']['TWRHEIGHT']      = round(twr_top_height - tower_base_height, precision)


        ## Blade Aerodnyamic Definition Inputs
        r = (inputs['r']-inputs['Rhub']) # get blade radius
        r[0]  = inputs['Rhub']
        r[-1] = inputs['Rtip']
         # qb_vt['Aero']['BlPos']          = r # --> BlSpn in OpenFast
        qb_vt['Aero']['BlPos']          = inputs['ref_axis_blade'][:,2] + inputs['Rhub']
        qb_vt['Aero']['NumBlNds']       = self.n_span
        qb_vt['Aero']['BlTwist']        = inputs['theta']
        qb_vt['Aero']['BlChord']        = inputs['chord']
        qb_vt['Aero']['XOffset']        =  inputs['ref_axis_blade'][:,1]
        qb_vt['Aero']['YOffset']        =  inputs['ref_axis_blade'][:,0]
        qb_vt['Aero']['Paxis']          =  inputs['le_location']
        qb_vt['Aero']['af_data']        = []
        
        # Set the Aero flag AFTabMod, deciding whether we use more Re per airfoil or user-defined tables (used for example in distributed aerodynamic control)
        # Double check definition of flaps in QBlade and adapt this snipped accordingly
        if qb_vt['Aero']['AFTabMod'] == 1:
            # If AFTabMod is the default coming form the schema, check the value from WISDEM, which might be set to 2 if more Re per airfoil are defined in the geometry yaml
            qb_vt['Aero']['AFTabMod'] = modopt["WISDEM"]["RotorSE"]["AFTabMod"]
        if self.n_tab > 1 and qb_vt['Aero']['AFTabMod'] == 1:
            raise Exception('This case has to be implemented in the WEIS QBldae coupling')
        elif self.n_tab > 1 and qb_vt['Aero']['AFTabMod'] == 2:
            raise Exception('This case has to be implemented in the WEIS QBldae coupling. The case of multiple user defined tables and multiple RE was triggered')
        
        for i in range(self.n_span): # No of blade radial stations
            qb_vt['Aero']['af_data'].append([])

            if qb_vt['Aero']['AFTabMod'] == 1:
                loop_index = 1
            elif qb_vt['Aero']['AFTabMod'] == 2:
                loop_index = self.n_Re
            else:
                loop_index = self.n_tab

            for j in range(loop_index): # Number of tabs or Re
                if qb_vt['Aero']['AFTabMod'] == 1:
                    unsteady = eval_unsteady(inputs['airfoils_aoa'], inputs['airfoils_cl'][i,:,0,0], inputs['airfoils_cd'][i,:,0,0], inputs['airfoils_cm'][i,:,0,0])
                elif qb_vt['Aero']['AFTabMod'] == 2:
                    unsteady = eval_unsteady(inputs['airfoils_aoa'], inputs['airfoils_cl'][i,:,j,0], inputs['airfoils_cd'][i,:,j,0], inputs['airfoils_cm'][i,:,j,0])
                else:
                    unsteady = eval_unsteady(inputs['airfoils_aoa'], inputs['airfoils_cl'][i,:,0,j], inputs['airfoils_cd'][i,:,0,j], inputs['airfoils_cm'][i,:,0,j])

                qb_vt['Aero']['af_data'][i].append({})

                qb_vt['Aero']['af_data'][i][j]['Re']        = inputs['airfoils_Re'][j]
                qb_vt['Aero']['af_data'][i][j]['Alpha']     = np.array(unsteady['Alpha'])
                qb_vt['Aero']['af_data'][i][j]['Cl']        = np.array(unsteady['Cl'])
                qb_vt['Aero']['af_data'][i][j]['Cd']        = np.array(unsteady['Cd'])
                qb_vt['Aero']['af_data'][i][j]['Cm']        = np.array(unsteady['Cm'])
        
        qb_vt['Aero']['af_coord']       = []
        qb_vt['Aero']['rthick']         = np.zeros(self.n_span)
        qb_vt['Aero']['ac']             = np.zeros(self.n_span)
        for i in range(self.n_span):
            qb_vt['Aero']['af_coord'].append({})
            qb_vt['Aero']['af_coord'][i]['x']  = inputs['coord_xy_interp'][i,:,0]
            qb_vt['Aero']['af_coord'][i]['y']  = inputs['coord_xy_interp'][i,:,1]
            qb_vt['Aero']['rthick'][i]         = inputs['rthick'][i]
            qb_vt['Aero']['ac'][i]             = inputs['ac'][i]

        # spanwise output positions of aerodynamic forces and moments
        r_out_target  = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        r = r/r[-1]
        idx_out       = [np.argmin(abs(r-ri)) for ri in r_out_target]
        self.R_out_AD = [qb_vt['Aero']['BlPos'][i] for i in idx_out] 
        del idx_out
        if len(self.R_out_AD) != len(np.unique(self.R_out_AD)):
            raise Exception('ERROR: the spanwise resolution is too coarse and does not support 9 channels along blade span. Please increase it in the modeling_options.yaml.')
        
        ## Blade structural definition inputs    

        # get the damping as a function of critical damping in case user didn't RAYLEIGHDMP or used USECRITDAMP
        if not qb_vt['Blade']['USERAYLEIGHDMP_ANISO'] and (qb_vt['Blade']['USECRITDAMP'] or qb_vt['Blade']['RAYLEIGHDMP'] == 0):
            if qb_vt['Blade']['RAYLEIGHDMP'] == 0:
                logger.warning(f"Setting Blade RAYLEIGHDMP to equivalent to value to {qb_vt['Blade']['CRITDAMP']}% of critical damping")
            beta =  (qb_vt['Blade']['CRITDAMP']/100) / (np.pi * inputs['flap_freq'])
            qb_vt['Blade']['RAYLEIGHDMP'] = float(beta)

        qb_vt['Blade']['r_curved'], qb_vt['Blade']['LENFRACT'] = self.calc_fractional_curved_length(inputs['ref_axis_blade'])

        if not modopt['SONATA']['flag'] and not qb_vt['Blade'].get('beamdyn_file'):
            strpit    =  inputs['beam:Tw_iner'] - inputs['theta']
        
            qb_vt['Blade']['MASSD']     =  inputs['beam:rhoA']
            # rotation_angle = np.radians(90.0 - strpit) # Calculate the rotation angle for coordinate transformation from OpenFAST to QBlade Chrono
            # qb_vt['Blade']['EIx']       =  abs(inputs['beam:EIxx'] * np.cos(rotation_angle) - inputs['beam:EIyy'] * np.sin(rotation_angle))
            # qb_vt['Blade']['EIy']       =  abs(inputs['beam:EIxx'] * np.sin(rotation_angle) + inputs['beam:EIyy'] * np.cos(rotation_angle))
            qb_vt['Blade']['EIx']       =  inputs['beam:EIyy']
            qb_vt['Blade']['EIy']       =  inputs['beam:EIxx']
            qb_vt['Blade']['EA']        =  inputs['beam:EA']
            qb_vt['Blade']['GJ']        =  inputs['beam:GJ']
            qb_vt['Blade']['GA']        =  np.zeros_like(inputs['beam:EA']) # only Euler beams for now 
            qb_vt['Blade']['STRPIT']    =  strpit
            qb_vt['Blade']['KSX']       =  np.zeros_like(inputs['beam:EA']) # only Euler beams for now
            qb_vt['Blade']['KSY']       =  np.zeros_like(inputs['beam:EA']) # only Euler beams for now
            qb_vt['Blade']['RGX']       =  np.sqrt(inputs['beam:flap_iner'] / inputs['beam:rhoA']) / inputs['chord']
            qb_vt['Blade']['RGY']       =  np.sqrt(inputs['beam:edge_iner'] / inputs['beam:rhoA']) / inputs['chord']
            qb_vt['Blade']['XCM']       =  inputs['beam:y_cg'] / inputs['chord'] # careful with the reference system conversion between QBlade CHRONO and OpenFAST
            qb_vt['Blade']['YCM']       =  inputs['beam:x_cg'] / inputs['chord']
            qb_vt['Blade']['XCE']       =  inputs['beam:y_ec'] / inputs['chord']
            qb_vt['Blade']['YCE']       =  inputs['beam:x_ec'] / inputs['chord']
            qb_vt['Blade']['XCS']       =  inputs['beam:y_sc'] / inputs['chord']
            qb_vt['Blade']['YCS']       =  inputs['beam:x_sc'] / inputs['chord']
        else:
            # path to beamdyn file in temporary folder, created by running sonata
            if not qb_vt['Blade'].get('beamdyn_file'):
                beamdyn_blade_file = os.path.join(weis_dir,'sonata_temp', self.QBLADE_namingOut + '_BeamDyn_Blade.dat')
            else:
                beamdyn_blade_file = os.path.join(os.path.dirname(self.options['opt_options']['fname_input_analysis']), self.options['modeling_options']['QBlade']['Blade']['beamdyn_file'])
                print(f"Using user provided beamdyn file {beamdyn_blade_file}")

            # read sonata output with fast beam dyn reader
            fast = InputReader_OpenFAST()
            fast.read_BeamDynBlade(beamdyn_blade_file)
            
            # Deleting the sonata_temp folder creates problem when restarting. Leaving it in for now.
            
            # if os.path.exists(os.path.join(weis_dir, 'sonata_temp')):
            #     shutil.rmtree(os.path.join(weis_dir, 'sonata_temp'))
            #     print(f"Directory {os.path.join(weis_dir, 'sonata_temp')} has been deleted.")
            # else:
            #     print(f"Directory {os.path.join(weis_dir, 'sonata_temp')} does not exist.")
            
            blade_6x6 = fast.fst_vt['BeamDynBlade']

            # Map beamdyn matrices to qblade format

            qb_vt['Blade_6x6']['LENFRACT'] = np.array(blade_6x6[0]['radial_stations'])
            qb_vt['Blade_6x6']['XCB'] = np.zeros_like(qb_vt['Blade_6x6']['LENFRACT'])
            qb_vt['Blade_6x6']['YCB'] = np.zeros_like(qb_vt['Blade_6x6']['LENFRACT'])
            qb_vt['Blade_6x6']['PITCH'] = np.zeros_like(qb_vt['Blade_6x6']['LENFRACT'])
            # Initialize lists for each K and M component
            qb_vt['Blade_6x6']['K11'] = []
            qb_vt['Blade_6x6']['K12'] = []
            qb_vt['Blade_6x6']['K13'] = []
            qb_vt['Blade_6x6']['K14'] = []
            qb_vt['Blade_6x6']['K15'] = []
            qb_vt['Blade_6x6']['K16'] = []
            qb_vt['Blade_6x6']['K22'] = []
            qb_vt['Blade_6x6']['K23'] = []
            qb_vt['Blade_6x6']['K24'] = []
            qb_vt['Blade_6x6']['K25'] = []
            qb_vt['Blade_6x6']['K26'] = []
            qb_vt['Blade_6x6']['K33'] = []
            qb_vt['Blade_6x6']['K34'] = []
            qb_vt['Blade_6x6']['K35'] = []
            qb_vt['Blade_6x6']['K36'] = []
            qb_vt['Blade_6x6']['K44'] = []
            qb_vt['Blade_6x6']['K45'] = []
            qb_vt['Blade_6x6']['K46'] = []
            qb_vt['Blade_6x6']['K55'] = []
            qb_vt['Blade_6x6']['K56'] = []
            qb_vt['Blade_6x6']['K66'] = []

            qb_vt['Blade_6x6']['M11'] = []
            qb_vt['Blade_6x6']['M12'] = []
            qb_vt['Blade_6x6']['M13'] = []
            qb_vt['Blade_6x6']['M14'] = []
            qb_vt['Blade_6x6']['M15'] = []
            qb_vt['Blade_6x6']['M16'] = []
            qb_vt['Blade_6x6']['M22'] = []
            qb_vt['Blade_6x6']['M23'] = []
            qb_vt['Blade_6x6']['M24'] = []
            qb_vt['Blade_6x6']['M25'] = []
            qb_vt['Blade_6x6']['M26'] = []
            qb_vt['Blade_6x6']['M33'] = []
            qb_vt['Blade_6x6']['M34'] = []
            qb_vt['Blade_6x6']['M35'] = []
            qb_vt['Blade_6x6']['M36'] = []
            qb_vt['Blade_6x6']['M44'] = []
            qb_vt['Blade_6x6']['M45'] = []
            qb_vt['Blade_6x6']['M46'] = []
            qb_vt['Blade_6x6']['M55'] = []
            qb_vt['Blade_6x6']['M56'] = []
            qb_vt['Blade_6x6']['M66'] = []

            # Loop over each radial station and extract K and M values
            for i in range(len(blade_6x6[0]['radial_stations'])):
                stiff_matrix = blade_6x6[0]['beam_stiff'][i]
                inertia_matrix = blade_6x6[0]['beam_inertia'][i]

                # Extract stiffness values (K values)
                qb_vt['Blade_6x6']['K11'].append(stiff_matrix[0, 0])
                qb_vt['Blade_6x6']['K12'].append(stiff_matrix[0, 1])
                qb_vt['Blade_6x6']['K13'].append(stiff_matrix[0, 2])
                qb_vt['Blade_6x6']['K14'].append(stiff_matrix[0, 3])
                qb_vt['Blade_6x6']['K15'].append(stiff_matrix[0, 4])
                qb_vt['Blade_6x6']['K16'].append(stiff_matrix[0, 5])
                qb_vt['Blade_6x6']['K22'].append(stiff_matrix[1, 1])
                qb_vt['Blade_6x6']['K23'].append(stiff_matrix[1, 2])
                qb_vt['Blade_6x6']['K24'].append(stiff_matrix[1, 3])
                qb_vt['Blade_6x6']['K25'].append(stiff_matrix[1, 4])
                qb_vt['Blade_6x6']['K26'].append(stiff_matrix[1, 5])
                qb_vt['Blade_6x6']['K33'].append(stiff_matrix[2, 2])
                qb_vt['Blade_6x6']['K34'].append(stiff_matrix[2, 3])
                qb_vt['Blade_6x6']['K35'].append(stiff_matrix[2, 4])
                qb_vt['Blade_6x6']['K36'].append(stiff_matrix[2, 5])
                qb_vt['Blade_6x6']['K44'].append(stiff_matrix[3, 3])
                qb_vt['Blade_6x6']['K45'].append(stiff_matrix[3, 4])
                qb_vt['Blade_6x6']['K46'].append(stiff_matrix[3, 5])
                qb_vt['Blade_6x6']['K55'].append(stiff_matrix[4, 4])
                qb_vt['Blade_6x6']['K56'].append(stiff_matrix[4, 5])
                qb_vt['Blade_6x6']['K66'].append(stiff_matrix[5, 5])

                # Extract inertia values (M values)
                qb_vt['Blade_6x6']['M11'].append(inertia_matrix[0, 0])
                qb_vt['Blade_6x6']['M12'].append(inertia_matrix[0, 1])
                qb_vt['Blade_6x6']['M13'].append(inertia_matrix[0, 2])
                qb_vt['Blade_6x6']['M14'].append(inertia_matrix[0, 3])
                qb_vt['Blade_6x6']['M15'].append(inertia_matrix[0, 4])
                qb_vt['Blade_6x6']['M16'].append(inertia_matrix[0, 5])
                qb_vt['Blade_6x6']['M22'].append(inertia_matrix[1, 1])
                qb_vt['Blade_6x6']['M23'].append(inertia_matrix[1, 2])
                qb_vt['Blade_6x6']['M24'].append(inertia_matrix[1, 3])
                qb_vt['Blade_6x6']['M25'].append(inertia_matrix[1, 4])
                qb_vt['Blade_6x6']['M26'].append(inertia_matrix[1, 5])
                qb_vt['Blade_6x6']['M33'].append(inertia_matrix[2, 2])
                qb_vt['Blade_6x6']['M34'].append(inertia_matrix[2, 3])
                qb_vt['Blade_6x6']['M35'].append(inertia_matrix[2, 4])
                qb_vt['Blade_6x6']['M36'].append(inertia_matrix[2, 5])
                qb_vt['Blade_6x6']['M44'].append(inertia_matrix[3, 3])
                qb_vt['Blade_6x6']['M45'].append(inertia_matrix[3, 4])
                qb_vt['Blade_6x6']['M46'].append(inertia_matrix[3, 5])
                qb_vt['Blade_6x6']['M55'].append(inertia_matrix[4, 4])
                qb_vt['Blade_6x6']['M56'].append(inertia_matrix[4, 5])
                qb_vt['Blade_6x6']['M66'].append(inertia_matrix[5, 5])

        if qb_vt['Blade']['lumped_blade_inertia']:
            if qb_vt['Blade_6x6']:
                raise ValueError("lumped_blade_inertia is only supported for the standard blade model.")
            mass = float(inputs['blade_mass'][0])
            r_cg = float(inputs['blade_span_cg'][0])
            inertia_hub = float(inputs['blade_moment_of_inertia'][0])
            if mass <= 0. or not inputs['r'][0] <= r_cg <= inputs['r'][-1]:
                raise ValueError('Invalid blade mass or spanwise CG.')
            inertia_cg = inertia_hub - mass * r_cg**2
            tolerance = 1.e-10 * max(abs(inertia_hub), 1.)
            if inertia_cg < -tolerance:
                raise ValueError('Equivalent blade inertia at the CG is negative.')
            inertia_cg = max(inertia_cg, 0.)
            position = float(np.interp(r_cg, inputs['r'], qb_vt['Blade']['LENFRACT']))
            if not 0. <= position <= 1. or not np.isclose(inertia_cg + mass * r_cg**2, inertia_hub):
                raise ValueError('Invalid equivalent lumped blade inertia.')
            qb_vt['Blade']['DISCTYPE'] = 0
            qb_vt['Blade']['DISC'] = 2
            qb_vt['Blade']['ADDMASS'] = [position, mass, inertia_cg]
            qb_vt['Blade']['MASSD'] = np.zeros_like(qb_vt['Blade']['MASSD'])

        ## Tower structural definition inputs
        # TODO OpenFAST seperates the tower dfinition in sectional and nodal properties. Nodal being the description used for Aerodyn while the sectional 
        # properties are used for ElastoDyn. QBlade defines the tower within 1 file only, hence, the nodal properties are interpolated onto the sectional positions
        twr_elev_nodes  = inputs['twr:z']
        twr_d_nodes = inputs['twr:outer_diameter']
        twr_elev_sections, _ = util.nodal2sectional(twr_elev_nodes) # equivalent to OpenFAST's z_sec
        twr_d_sections, _ = util.nodal2sectional(twr_d_nodes)
        twr_wallT_sections = inputs['twr:wall_thickness']
        sec_loc = (twr_elev_sections - twr_elev_sections[0]) / (twr_elev_sections[-1] - twr_elev_sections[0])

        # The diameter and drag coefficients can't be averged between nodes since it is used for aero drag calculations
        # the diameters is hence interpolated linearla between the first and last node onto the sectional positions
        twr_aero_d_sections = np.interp(np.linspace(twr_elev_nodes[0],twr_elev_nodes[-1],len(sec_loc)), twr_elev_nodes, twr_d_nodes)
        twr_aero_cd = np.interp(np.linspace(twr_elev_nodes[0],twr_elev_nodes[-1],len(sec_loc)), twr_elev_nodes, inputs['twr:cd'])
        itube = cs.Tube(twr_d_sections, twr_wallT_sections)
        Az = itube.Area

        if qb_vt['Tower']['USECRITDAMP'] or qb_vt['Tower']['RAYLEIGHDMP'] == 0:
            if qb_vt['Tower']['RAYLEIGHDMP'] == 0:
                logger.warning(f"Setting Tower RAYLEIGHDMP to equivalent to value to {qb_vt['Tower']['CRITDAMP']}% of critical damping")
            beta =  (qb_vt['Tower']['CRITDAMP']/100) / (np.pi * inputs['twr_freq'])
            qb_vt['Tower']['RAYLEIGHDMP'] = float(beta)

        qb_vt['Tower']['LENFRACT']  = sec_loc
        qb_vt['Tower']['MASSD']     = inputs['twr:rhoA']
        qb_vt['Tower']['EIx']       = inputs['twr:EIxx']
        qb_vt['Tower']['EIy']       = inputs['twr:EIyy']
        qb_vt['Tower']['EA']        = inputs['twr:EA']
        qb_vt['Tower']['GJ']        = inputs['twr:GJ']
        qb_vt['Tower']['GA']        = inputs['twr:G']*Az
        qb_vt['Tower']['STRPIT']    = np.zeros_like(sec_loc)
        qb_vt['Tower']['KSX']       = np.ones_like(sec_loc)*0.5
        qb_vt['Tower']['KSY']       = np.ones_like(sec_loc)*0.5
        qb_vt['Tower']['RGX']       = np.zeros_like(sec_loc)
        qb_vt['Tower']['RGY']       = np.zeros_like(sec_loc)
        qb_vt['Tower']['XCM']       = np.zeros_like(sec_loc)
        qb_vt['Tower']['YCM']       = np.zeros_like(sec_loc)
        qb_vt['Tower']['XCE']       = np.zeros_like(sec_loc)
        qb_vt['Tower']['YCE']       = np.zeros_like(sec_loc)
        qb_vt['Tower']['XCS']       = np.zeros_like(sec_loc)
        qb_vt['Tower']['YCS']       = np.zeros_like(sec_loc)
        qb_vt['Tower']['DIA']       = twr_aero_d_sections
        qb_vt['Tower']['CD']        = twr_aero_cd

        if qb_vt['Tower']['lumped_tower_inertia']:
            # Condense the same distributed mass table written for the full
            # QBlade model.  The WISDEM aggregate tower properties can differ
            # from this table, so use its exact piecewise-linear mass moments.
            tower_height = float(qb_vt['Main']['TWRHEIGHT'])
            z = tower_height * qb_vt['Tower']['LENFRACT']
            mass_density = qb_vt['Tower']['MASSTUNER'] * qb_vt['Tower']['MASSD']
            dz = np.diff(z)
            mass_slope = np.diff(mass_density) / dz
            mass_offset = mass_density[:-1] - mass_slope * z[:-1]

            mass = np.sum(mass_offset * dz + 0.5 * mass_slope * (z[1:]**2 - z[:-1]**2))
            first_moment = np.sum(0.5 * mass_offset * (z[1:]**2 - z[:-1]**2)
                                  + mass_slope / 3.0 * (z[1:]**3 - z[:-1]**3))
            second_moment = np.sum(mass_offset / 3.0 * (z[1:]**3 - z[:-1]**3)
                                   + mass_slope / 4.0 * (z[1:]**4 - z[:-1]**4))
            z_cg = first_moment / mass

            inertia_base = inputs['tower_I_base']
            inertia_base = inertia_base.copy()
            inertia_base[:2] = second_moment
            inertia_base[2] /= 3.0
            inertia_cg = inertia_base.copy()
            inertia_cg[:2] -= mass * z_cg**2
            tolerance = 1.e-10 * max(np.max(np.abs(inertia_base)), 1.)
            if mass <= 0. or tower_height <= 0. or not 0. <= z_cg <= tower_height:
                raise ValueError('Invalid tower mass or center of mass.')
            if np.any(inertia_cg[:3] < -tolerance):
                raise ValueError('Equivalent tower inertia at the CG is negative.')
            inertia_cg[:3] = np.maximum(inertia_cg[:3], 0.)
            position = float(z_cg / tower_height)
            qb_vt['Tower']['DISCTYPE'] = 0
            qb_vt['Tower']['DISC'] = 2
            qb_vt['Tower']['ADDMASS'] = [position, mass, *inertia_cg]
            qb_vt['Tower']['MASSD'] = np.zeros_like(qb_vt['Tower']['MASSD'])
    
        ## Sub-Structure QBladeOcean structural definition inputs
        if modopt['flags']['offshore']: # only if an offshore turbine is modeled
            
            qb_vt['QBladeOcean']['WATERDEPTH'] = float(inputs['water_depth'])
            qb_vt['QBladeOcean']['WATERDENSITY'] = float(inputs['rho_water'])
            qb_vt['QBladeOcean']['ADVANCEDBUOYANCY'] = int(qb_vt['QBladeOcean']['ADVANCEDBUOYANCY'])
            
            if not qb_vt['QBladeOcean']['override_wave']:
                qb_vt['QBladeOcean']['SIGHEIGHT'] = float(inputs['Hsig_wave'])
                qb_vt['QBladeOcean']['PEAKPERIOD'] = float(inputs['Tsig_wave'])
                qb_vt['QBladeOcean']['DIRMEAN'] = float(inputs['beta_wave'])   #TO DO: this is a single "mean" value for multiple simulations? COde seems to only pass once through this function
            else:
                if len(qb_vt['QSim']['MEANINF']) != len(qb_vt['QBladeOcean']['SIGHEIGHT']) != len(qb_vt['QBladeOcean']['PEAKPERIOD']):
                    qb_vt['QBladeOcean']['SIGHEIGHT'] = np.ones_like(qb_vt['QSim']['MEANINF']) * 5
                    qb_vt['QBladeOcean']['PEAKPERIOD'] = np.ones_like(qb_vt['QSim']['MEANINF']) * 1
                    qb_vt['QBladeOcean']['DIRMEAN'] = np.zeros_like(qb_vt['QSim']['MEANINF'])
                    logger.warning("WARNING: inconsistent number of cases found len(SIGHEIGHT) != len(PEAKPERIOD) != len(MEANINF)! 'SIGHEIGHT' and 'PEAKPERIOD' are set to default values (5m and 10s)")
            
            if modopt['flags']['monopile']:
                qb_vt['QBladeOcean']['ISFLOATING']  =  False
                self._set_substructure_mass(qb_vt['QBladeOcean'], inputs['platform_mass'])
                qb_vt['QBladeOcean']['SUB_INER']    = inputs["platform_I_total"][0:3]
                qb_vt['QBladeOcean']['REF_COG_POS'] = inputs['platform_total_center_of_mass']
                qb_vt['QBladeOcean']['SUB_HYDROADDEDMASS'] = np.vstack( tuple([qb_vt['QBladeOcean']['SUB_HYDROADDEDMASS'+str(m+1)] for m in range(6)]) )
                qb_vt['QBladeOcean']['SUB_HYDROSTIFFNESS'] = np.vstack( tuple([qb_vt['QBladeOcean']['SUB_HYDROSTIFFNESS'+str(m+1)] for m in range(6)]) )
                qb_vt['QBladeOcean']['SUB_HYDRODAMPING'] = np.vstack( tuple([qb_vt['QBladeOcean']['SUB_HYDRODAMPING'+str(m+1)] for m in range(6)]) )
                qb_vt['QBladeOcean']['SUB_HYDROQUADDAMPING'] = np.vstack( tuple([qb_vt['QBladeOcean']['SUB_HYDROQUADDAMPING'+str(m+1)] for m in range(6)]))
                qb_vt['QBladeOcean']['NMooLines'] = 0
                qb_vt['QBladeOcean']['NMooMembers'] = 0

                subconstraint_tp = np.array([])
                subconstraint_gd = np.array([])
                
                mono_d = inputs['monopile_outer_diameter']
                mono_t = inputs['monopile_wall_thickness']                
                mono_elev = inputs['monopile_z']
                n_joints = len(mono_d[1:]) # Omit submerged pile
                n_members = n_joints - 1
                joints_xyz = np.c_[np.zeros((n_joints,2)), mono_elev[1:]]
                joints_xyz[:,2] += float(inputs['water_depth'])
                N1 = np.arange( n_members, dtype=np.int_ ) + 1
                N2 = np.arange( n_members, dtype=np.int_ ) + 2
                ijoints = np.arange(n_joints, dtype=np.int_) + 1
                imembers = np.arange(n_members, dtype=np.int_) + 1
                members_name = []
                for k in range(n_members):
                    members_name.append(f"member_{k}")

                # find and set constraints to the TP and and the ground
                tp_index = np.argmax(joints_xyz[:, 2])
                g_index = np.argmin(joints_xyz[:, 2])
                subconstraint_tp = np.append(subconstraint_tp, tp_index + 1).astype(int)
                subconstraint_gd  = np.append(subconstraint_gd, g_index +1).astype(int)
                
                # flexible members are required for monopile structures
                d_coarse = util.nodal2sectional(mono_d[1:])[0] # Don't need deriv
                t_coarse = mono_t[1:]
                A_coarse = (d_coarse**2 - (d_coarse-2*t_coarse)**2) * np.pi/4.  # area
                J_coarse = (d_coarse**4 - (d_coarse-2*t_coarse)**4) * np.pi/32. # polar moment of inertia
                I_coarse = (d_coarse**4 - (d_coarse-2*t_coarse)**4)  * np.pi/64 # area moment of inertia
                qb_vt['QBladeOcean']['SubElemElemID']   = imembers
                qb_vt['QBladeOcean']['NElements']       = imembers
                qb_vt['QBladeOcean']['SubElemMASSD']    = inputs['monopile_rho'][1] * A_coarse
                qb_vt['QBladeOcean']['SubElemEIx']      = inputs['monopile_E'][1] * I_coarse
                qb_vt['QBladeOcean']['SubElemEIy']      = inputs['monopile_E'][1] * I_coarse
                qb_vt['QBladeOcean']['SubElemEA']       = inputs['monopile_E'][1] * A_coarse
                qb_vt['QBladeOcean']['SubElemGJ']       = inputs['monopile_G'][1] * J_coarse
                qb_vt['QBladeOcean']['SubElemGA']       = inputs['monopile_G'][1] * A_coarse
                qb_vt['QBladeOcean']['SubElemSTRPIT']   = np.zeros_like(imembers)
                qb_vt['QBladeOcean']['SubElemKSX']      = np.ones_like(imembers)*0.5
                qb_vt['QBladeOcean']['SubElemKSY']      = np.ones_like(imembers)*0.5
                qb_vt['QBladeOcean']['SubElemRGX']      = np.sqrt(I_coarse/A_coarse)
                qb_vt['QBladeOcean']['SubElemRGY']      = np.sqrt(I_coarse/A_coarse)
                qb_vt['QBladeOcean']['SubElemXCM']      = np.zeros_like(imembers)
                qb_vt['QBladeOcean']['SubElemYCM']      = np.zeros_like(imembers)
                qb_vt['QBladeOcean']['SubElemXCE']      = np.zeros_like(imembers)
                qb_vt['QBladeOcean']['SubElemYCE']      = np.zeros_like(imembers)
                qb_vt['QBladeOcean']['SubElemXCS']      = np.zeros_like(imembers)
                qb_vt['QBladeOcean']['SubElemYCS']      = np.zeros_like(imembers)
                qb_vt['QBladeOcean']['SubElemDIA']      = d_coarse
                qb_vt['QBladeOcean']['SubElemDAMP']     = np.ones_like(imembers) * 0.01 # TODO
                
                subconstraint = np.array([subconstraint_tp[0], subconstraint_gd[0]])
                n_constraints = subconstraint.shape[0]
                iconstraints = np.arange(subconstraint.shape[0], dtype=np.int_) + 1
                qb_vt['QBladeOcean']['NSubConstr'] = n_constraints
                qb_vt['QBladeOcean']['SubConstr_ID'] = iconstraints
                qb_vt['QBladeOcean']['SubConstr_JntID'] = subconstraint.astype(int)
                qb_vt['QBladeOcean']['SubConstr_Jnt2ID'] = np.zeros_like(subconstraint)
                qb_vt['QBladeOcean']['SubConstr_TP']     = np.ones_like(subconstraint) * [1,0]
                qb_vt['QBladeOcean']['SubConstr_Ground'] = np.ones_like(subconstraint) * [0,1]
                qb_vt['QBladeOcean']['SubConstr_Spring'] = np.zeros_like(subconstraint)
                qb_vt['QBladeOcean']['SubConstr_DoF_tX'] = np.ones_like(subconstraint)
                qb_vt['QBladeOcean']['SubConstr_DoF_tY'] = np.ones_like(subconstraint)
                qb_vt['QBladeOcean']['SubConstr_DoF_tZ'] = np.ones_like(subconstraint)
                qb_vt['QBladeOcean']['SubConstr_DoF_rX'] = np.ones_like(subconstraint)
                qb_vt['QBladeOcean']['SubConstr_DoF_rY'] = np.ones_like(subconstraint)
                qb_vt['QBladeOcean']['SubConstr_DoF_rZ'] = np.ones_like(subconstraint)
                qb_vt['QBladeOcean']['TP_INTERFACE_POS'] = joints_xyz[tp_index, :] # this is not an input in windIO for monopiles. we'll use the maximum z elevation instead

                # Find the members where the 9 channels of SubDyn should be placed for pos-processing purposes
                grid_joints_monopile = (joints_xyz[:,2] - joints_xyz[0,2]) / (joints_xyz[-1,2] - joints_xyz[0,2])
                n_channels = 9
                grid_target = np.linspace(0., 0.999999999, n_channels)
                idx_out = [np.where(grid_i >= grid_joints_monopile)[0][-1] for grid_i in grid_target]
                idx_out = np.unique(idx_out)
                qb_vt['QBladeOcean']['NSub_Sensors'] = len(idx_out)
                qb_vt['QBladeOcean']['SUB_Sensors'] = [idx+1 for idx in idx_out] # index of the member
                qb_vt['QBladeOcean']['SUB_Sensors_RelPos'] =  [0] * (len(idx_out) - 1) + [1.0]  # relative position along the member, should be 0 except for the last one
                self.Z_out_QBO_mpl = [grid_joints_monopile[i] for i in idx_out]
                del idx_out
                
            elif modopt['flags']['floating']: 
                qb_vt['QBladeOcean']['ISFLOATING']  =  True
                self._set_substructure_mass(qb_vt['QBladeOcean'], inputs['platform_mass'])
                qb_vt['QBladeOcean']['SUB_INER']    = inputs["platform_I_total"][0:3]
                qb_vt['QBladeOcean']['SUB_HYDROADDEDMASS'] = np.vstack( tuple([qb_vt['QBladeOcean']['SUB_HYDROADDEDMASS'+str(m+1)] for m in range(6)]) )
                qb_vt['QBladeOcean']['SUB_HYDROSTIFFNESS'] = np.vstack( tuple([qb_vt['QBladeOcean']['SUB_HYDROSTIFFNESS'+str(m+1)] for m in range(6)]) )
                qb_vt['QBladeOcean']['SUB_HYDRODAMPING'] = np.vstack( tuple([qb_vt['QBladeOcean']['SUB_HYDRODAMPING'+str(m+1)] for m in range(6)]) )
                qb_vt['QBladeOcean']['SUB_HYDROQUADDAMPING'] = np.vstack( tuple([qb_vt['QBladeOcean']['SUB_HYDROQUADDAMPING'+str(m+1)] for m in range(6)]))
                
                # Floater geometry definition
                joints_xyz = np.empty((0, 3))
                N1 = np.array([], dtype=np.int_)
                N2 = np.array([], dtype=np.int_)
                d_coarse = np.array([])
                t_coarse = np.array([])
                subconstraint_TP = np.array([])
                members_name = []
                # Rectangular member accumulators
                side_a_coarse = np.array([])
                side_b_coarse = np.array([])
                diam_rect_coarse = np.array([])
                elem_is_rect = np.array([], dtype=bool)
                member_joint_start = {}  # k -> 0-based joint index of first node (all members)
                member_joint_end   = {}  # k -> 0-based joint index of last node (all members)
                member_cd_reduced = np.array([])
                member_ca_reduced = np.array([])
                member_cp_reduced = np.array([])
                member_cdy_reduced = np.array([])
                member_cay_reduced = np.array([])
                member_cpy_reduced = np.array([])

                # Look over members and grab all nodes and internal connections
                n_member = modopt["floating"]["members"]["n_members"]
                n_floating_members = n_member
                for k in range(n_member):
                    outer_shape_k = modopt["floating"]["members"]["outer_shape"][k]
                    name = modopt["floating"]["members"]["name"][k]

                    s_grid = inputs[f"member{k}:s"]
                    i_cd = np.atleast_1d(inputs[f"member{k}:Cd"])
                    i_ca = np.atleast_1d(inputs[f"member{k}:Ca"])

                    if qb_vt['QBladeOcean']['override_morison_coefficients']:
                        # For now coefficients are treated as constant per member.
                        # We consume the first value; this can be extended later via interpolation.
                        cd0 = float(qb_vt['QBladeOcean']['HydroCdN'][name][0])
                        ca0 = float(qb_vt['QBladeOcean']['HydroCaN'][name][0])
                        cp0 = float(qb_vt['QBladeOcean'].get('HydroCpN', {}).get(name, [0.0, 0.0])[0])
                    else:
                        cd0 = float(i_cd[0])
                        ca0 = float(i_ca[0])
                        cp0 = 1.0   # default cp = 1
                        if i_cd.size > 1 and not np.allclose(i_cd, cd0):
                            logger.warning(
                                f"QBladeOcean: member{k}:Cd varies along member length; using first value ({cd0}) for HYDROMEMBERCOEFF mapping."
                            )
                        if i_ca.size > 1 and not np.allclose(i_ca, ca0):
                            logger.warning(
                                f"QBladeOcean: member{k}:Ca varies along member length; using first value ({ca0}) for HYDROMEMBERCOEFF mapping."
                            )

                    # if the member is rectangular also assign coefficients in the y-direction    
                    if outer_shape_k == "rectangular":
                        i_side_a = inputs[f"member{k}:side_length_a"]
                        i_side_b = inputs[f"member{k}:side_length_b"]
                        idiam = np.maximum(i_side_a, i_side_b)  # use max dimension as reference for grid generation
                        if qb_vt['QBladeOcean']['override_morison_coefficients']:
                            cdy0 = float(qb_vt['QBladeOcean'].get('HydroCdNy', {}).get(name, [0.0, 0.0])[0])
                            cay0 = float(qb_vt['QBladeOcean'].get('HydroCaNy', {}).get(name, [0.0, 0.0])[0])
                            cpy0 = float(qb_vt['QBladeOcean'].get('HydroCpNy', {}).get(name, [cp0, cp0])[0])
                        else:
                            i_cdy = np.atleast_1d(inputs[f"member{k}:Cdy"])
                            i_cay = np.atleast_1d(inputs[f"member{k}:Cay"])
                            cdy0 = float(i_cdy[0])
                            cay0 = float(i_cay[0])
                            cpy0 = cp0  # no separate y-direction pressure in geometry; mirror x-direction value

                    else:
                        idiam = inputs[f"member{k}:outer_diameter"]
                    s_coarse = make_coarse_grid(s_grid, idiam)
                    s_coarse = np.unique( np.minimum( np.maximum(s_coarse, inputs[f"member{k}:s_ghost1"]), inputs[f"member{k}:s_ghost2"]) )
                    id_coarse = np.interp(s_coarse, s_grid, idiam)
                    it_coarse = util.sectional_interp(s_coarse, s_grid, inputs[f"member{k}:wall_thickness"])
                    xyz0 = inputs[f"member{k}:joint1"]
                    xyz1 = inputs[f"member{k}:joint2"]
                    dxyz = xyz1 - xyz0
                    inode_xyz = np.outer(s_coarse, dxyz) + xyz0[np.newaxis, :]

                    # interpolate tapered members if necessary
                    if not all(i == id_coarse[0] for i in id_coarse) :
                        id_members = np.array([])
                        it_members = np.array([])
                        inode_xyz_interp = inode_xyz
                        inserted_nodes = 0
                        imembers_name = []
                        for idx in range(1,len(id_coarse)):
                            if id_coarse[idx] != id_coarse[idx - 1]:
                                node_distance = np.linalg.norm(inode_xyz[idx-1, :] - inode_xyz[idx, :]) # distance between joints
                                num_samples = self.calculate_num_samples(node_distance)
                                nodes_interp =  np.zeros((num_samples, 3)) 
                                id_interp = np.array([])
                                it_interp = np.array([])
                                for dim in range(3):
                                    nodes_interp[:, dim] = np.linspace(inode_xyz[idx-1, dim], inode_xyz[idx, dim], num_samples)
                                    if nodes_interp[0, dim] != nodes_interp[-1, dim]:
                                        # midpoints = (nodes_interp[:-1, dim] + nodes_interp[1:, dim]) / 2
                                        id_interp = np.interp(nodes_interp[:, dim], [inode_xyz[idx-1, dim], inode_xyz[idx, dim]], [id_coarse[idx-1], id_coarse[idx]])
                                        it_interp = np.interp(nodes_interp[:, dim], [inode_xyz[idx-1, dim], inode_xyz[idx, dim]], [it_coarse[idx-1], it_coarse[idx]])
                                id_interp_members = (id_interp[:-1] + id_interp[1:]) / 2
                                it_interp_member = (it_interp[:-1] + it_interp[1:]) / 2

                                inode_xyz_interp = np.insert(inode_xyz_interp, idx+inserted_nodes, nodes_interp[1:-1], axis=0)
                                id_members = np.append(id_members, id_interp_members)
                                it_members = np.append(it_members, it_interp_member)
                                inserted_nodes += nodes_interp[1:-1].shape[0]
                            else:
                                id_member = (id_coarse[idx] + id_coarse[idx - 1]) / 2
                                it_member = (it_coarse[idx] + it_coarse[idx - 1]) / 2
                                id_members = np.append(id_members, id_member)
                                it_members = np.append(it_members, it_member)
                            
                        inode_xyz = inode_xyz_interp # update the interpolated nodes
                        id_coarse = id_members
                        it_coarse = it_members

                        for member in range(len(id_members)):
                            members_name.append(f"{modopt['floating']['members']['name'][k]}_{member}") # add an extension to the name of the interpolated members:
                            # members_cd = np.append(members_cd, modopt['floating']['members']['Cd']) # dubplicate the drag coefficient for the interpolated members
                    else:
                        id_members = np.array([])
                        it_members = np.array([])
                        # use a member diameter instead of joint diameter also if the member is not tapered
                        id_member = (id_coarse[:-1] + id_coarse[1:]) / 2
                        it_member = (it_coarse[:-1] + it_coarse[1:]) / 2
                        id_members = np.append(id_members, id_member)
                        it_members = np.append(it_members, it_member)
                        id_coarse = id_members
                        it_coarse = it_members
                        members_name.append(modopt["floating"]["members"]["name"][k])
                        # members_cd = np.append(members_cd, modopt['floating']['members']['Cd'])
                    
                    inode_range = np.arange(inode_xyz.shape[0] - 1)

                    nk = joints_xyz.shape[0]
                    N1 = np.append(N1, nk + inode_range + 1)
                    N2 = np.append(N2, nk + inode_range + 2)
                    n_new_elems = len(inode_range)

                    member_cd_reduced = np.append(member_cd_reduced, np.full(n_new_elems, cd0))
                    member_ca_reduced = np.append(member_ca_reduced, np.full(n_new_elems, ca0))
                    member_cp_reduced = np.append(member_cp_reduced, np.full(n_new_elems, cp0))
                    if outer_shape_k == "rectangular":
                        member_cdy_reduced = np.append(member_cdy_reduced, np.full(n_new_elems, cdy0))
                        member_cay_reduced = np.append(member_cay_reduced, np.full(n_new_elems, cay0))
                        member_cpy_reduced = np.append(member_cpy_reduced, np.full(n_new_elems, cpy0))
                    else:
                        member_cdy_reduced = np.append(member_cdy_reduced, np.full(n_new_elems, cd0))
                        member_cay_reduced = np.append(member_cay_reduced, np.full(n_new_elems, ca0))
                        member_cpy_reduced = np.append(member_cpy_reduced, np.full(n_new_elems, cp0))


                    if outer_shape_k == "rectangular":
                        # Interpolate side_a and side_b at node positions along the member
                        s_nodes = np.linspace(0.0, 1.0, inode_xyz.shape[0])
                        ia_nodes = np.interp(s_nodes, s_grid, i_side_a)
                        ib_nodes = np.interp(s_nodes, s_grid, i_side_b)
                        ia_elems = (ia_nodes[:-1] + ia_nodes[1:]) / 2
                        ib_elems = (ib_nodes[:-1] + ib_nodes[1:]) / 2
                        side_a_coarse    = np.append(side_a_coarse,    ia_elems)
                        side_b_coarse    = np.append(side_b_coarse,    ib_elems)
                        diam_rect_coarse = np.append(diam_rect_coarse, np.sqrt((ia_elems*ib_elems)/np.pi)*2)#   np.maximum(ia_elems, ib_elems))
                        elem_is_rect     = np.append(elem_is_rect,     np.ones(n_new_elems, dtype=bool))
                        d_coarse         = np.append(d_coarse,         np.zeros(n_new_elems))  # placeholder
                        member_joint_start[k] = nk
                        member_joint_end[k]   = nk + inode_xyz.shape[0] - 1
                    else:
                        d_coarse      = np.append(d_coarse,      id_coarse)
                        side_a_coarse = np.append(side_a_coarse, np.zeros(n_new_elems))
                        side_b_coarse = np.append(side_b_coarse, np.zeros(n_new_elems))
                        diam_rect_coarse = np.append(diam_rect_coarse, np.zeros(n_new_elems))
                        elem_is_rect  = np.append(elem_is_rect,  np.zeros(n_new_elems, dtype=bool))
                        member_joint_start[k] = nk
                        member_joint_end[k]   = nk + inode_xyz.shape[0] - 1

                    t_coarse = np.append(t_coarse, it_coarse)  
                    joints_xyz = np.append(joints_xyz, inode_xyz, axis=0)

                    # check if member is connected to transition piece
                    if inputs['transition_node'] in joints_xyz:
                        subconstraint_TP = np.append(subconstraint_TP, nk + 1).astype(int)

                if qb_vt['QBladeOcean']['POTFLOW']:
                    # TODO either load pot flow files or let PyHAMS calculate the pot flow coefficients here
                    qb_vt['QBladeOcean']['USE_RADIATION'] = True
                    qb_vt['QBladeOcean']['USE_EXCITATION'] = True
                    qb_vt['QBladeOcean']['STATICBUOYANCY'] = True                

                qb_vt['QBladeOcean']['REF_COG_POS']         = inputs['platform_total_center_of_mass']
                qb_vt['QBladeOcean']['TP_INTERFACE_POS']    = inputs['transition_node'] # this is a seperate input in the substructure file required in QBladeOcean

                if not qb_vt['QBladeOcean']['IsBuoy'] and len(qb_vt['QBladeOcean']['POT_HST_FILE']) > 0:
                    qb_vt['QBladeOcean']['SUB_HYDROCONSTFORCE'][2] = float(inputs['platform_displacement']) * float(inputs['rho_water']) * 9.81
                elif qb_vt['QBladeOcean']['IsBuoy'] and len(qb_vt['QBladeOcean']['POT_HST_FILE']) > 0:
                    qb_vt['QBladeOcean']['POT_HST_FILE'] = ''
                    logger.warning('WARNING: isBuoy is set to 1 AND an .hst file is provided. Buoyancy will be estimated based on explicit buoyancy!')
                elif not qb_vt['QBladeOcean']['IsBuoy'] and qb_vt['QBladeOcean']['ADVANCEDBUOYANCY'] and len(qb_vt['QBladeOcean']['POT_HST_FILE']) > 0:
                    qb_vt['QBladeOcean']['ADVANCEDBUOYANCY'] = False
                    logger.warning('WARNING: An .hst file plus a constant force is used for buoyancy calculation. ADVANCEDBUOYANCY is hence set to False')                    

                # Joint table information
                idx = np.where(joints_xyz[:,2] == -qb_vt['QBladeOcean']['WATERDEPTH'])[0]
                if len(idx) > 0:
                    joints_xyz[idx,2] += 1e-2

                # Store data
                n_joints = joints_xyz.shape[0]
                n_members = N1.shape[0]
                ijoints = np.arange(n_joints, dtype=np.int_) + 1
                imembers = np.arange(n_members, dtype=np.int_) + 1

                ########## This is required to interpret the HEXAFLOAT ##########
                # If the user wants to remove the constrain to the TP for a member (e.g. hexafloat counter weight)  
                # for idx in range(len(qb_vt['QBladeOcean']['remove_TP_constraint'])): 
                #     del_member = members_name.index(qb_vt['QBladeOcean']['remove_TP_constraint'][idx])
                #     subconstraint_TP = np.delete(subconstraint_TP , del_member)
                
                # Substructure constraints
                n_constraints = subconstraint_TP.shape[0]
                iconstraints = np.arange(subconstraint_TP.shape[0], dtype=np.int_) + 1
                qb_vt['QBladeOcean']['NSubConstr'] = n_constraints
                qb_vt['QBladeOcean']['SubConstr_ID'] = iconstraints
                qb_vt['QBladeOcean']['SubConstr_JntID'] = subconstraint_TP.astype(int)
                qb_vt['QBladeOcean']['SubConstr_Jnt2ID'] = np.zeros_like(subconstraint_TP)
                qb_vt['QBladeOcean']['SubConstr_TP'] = np.ones_like(subconstraint_TP)
                qb_vt['QBladeOcean']['SubConstr_Ground'] = np.zeros_like(subconstraint_TP)
                qb_vt['QBladeOcean']['SubConstr_Spring'] = np.zeros_like(subconstraint_TP)
                qb_vt['QBladeOcean']['SubConstr_DoF_tX'] = np.ones_like(subconstraint_TP)
                qb_vt['QBladeOcean']['SubConstr_DoF_tY'] = np.ones_like(subconstraint_TP)
                qb_vt['QBladeOcean']['SubConstr_DoF_tZ'] = np.ones_like(subconstraint_TP)
                qb_vt['QBladeOcean']['SubConstr_DoF_rX'] = np.ones_like(subconstraint_TP)
                qb_vt['QBladeOcean']['SubConstr_DoF_rY'] = np.ones_like(subconstraint_TP)
                qb_vt['QBladeOcean']['SubConstr_DoF_rZ'] = np.ones_like(subconstraint_TP)


            if not modopt['flags']['floating']:
                # Keep empty floating-member bookkeeping so shared downstream blocks
                # can run for monopile and floating without extra branching.
                n_floating_members = 0
                member_joint_start = {}
                member_joint_end = {}

            ## The following needs to be set for all offshore substructure files:
            # Hydro Coefficients floater    
            floater_hydro_cdN = np.empty(0)
            floater_hydro_caN = np.empty(0)
            floater_hydro_cpN = np.empty(0) 
            nfloater_hydro_coeffs = 0

            # Separate dedup maps: circular members → HYDROMEMBERCOEFF (x-direction only)
            #                      rectangular members → HYDROMEMBERCOEFF_RECT (x + y direction)
            floater_hydro_rect_cdNx = np.empty(0)
            floater_hydro_rect_caNx = np.empty(0)
            floater_hydro_rect_cpNx = np.empty(0)
            floater_hydro_rect_cdNy = np.empty(0)
            floater_hydro_rect_caNy = np.empty(0)
            floater_hydro_rect_cpNy = np.empty(0)

            if modopt['flags']['floating']:
                if member_cd_reduced.shape[0] != n_members:
                    raise RuntimeError(
                        f"QBladeOcean: member coefficient bookkeeping mismatch (n_members={n_members}, cd_entries={member_cd_reduced.shape[0]})."
                    )

                if qb_vt['QBladeOcean']['POTFLOW']:
                    if np.any(np.abs(member_ca_reduced) > 0.0) or np.any(np.abs(member_cp_reduced) > 0.0):
                        logger.warning(
                            "QBladeOcean: POTFLOW=True, forcing member CaN and CpN to 0.0 to avoid double-counting added mass with radiation terms."
                        )

                    member_ca_reduced[:] = 0.0
                    member_cp_reduced[:] = 0.0
                    member_cay_reduced[elem_is_rect] = 0.0
                    member_cpy_reduced[elem_is_rect] = 0.0

                circ_coeff_map = {}
                rect_coeff_map = {}
                hycoid = np.zeros(n_members, dtype=np.int_)
                hycoid_rect = np.zeros(n_members, dtype=np.int_)
                for i in range(n_members):
                    cd_i  = float(member_cd_reduced[i])
                    ca_i  = float(member_ca_reduced[i])
                    cp_i  = float(member_cp_reduced[i])
                    cdy_i = float(member_cdy_reduced[i])
                    cay_i = float(member_cay_reduced[i])
                    cpy_i = float(member_cpy_reduced[i])
                    if elem_is_rect[i]:
                        # Rectangular members keep an independent coefficient table.
                        key = (round(cd_i, 8), round(ca_i, 8), round(cp_i, 8),
                               round(cdy_i, 8), round(cay_i, 8), round(cpy_i, 8))
                        if key not in rect_coeff_map:
                            rect_coeff_map[key] = len(floater_hydro_rect_cdNx) + 1
                            floater_hydro_rect_cdNx = np.append(floater_hydro_rect_cdNx, cd_i)
                            floater_hydro_rect_caNx = np.append(floater_hydro_rect_caNx, ca_i)
                            floater_hydro_rect_cpNx = np.append(floater_hydro_rect_cpNx, cp_i)
                            floater_hydro_rect_cdNy = np.append(floater_hydro_rect_cdNy, cdy_i)
                            floater_hydro_rect_caNy = np.append(floater_hydro_rect_caNy, cay_i)
                            floater_hydro_rect_cpNy = np.append(floater_hydro_rect_cpNy, cpy_i)
                        hycoid_rect[i] = rect_coeff_map[key]
                        hycoid[i] = 0  # not used in HYDROMEMBERCOEFF for rect members
                    else:
                        # Circular members use the standard HYDROMEMBERCOEFF table.
                        key = (round(cd_i, 8), round(ca_i, 8), round(cp_i, 8))
                        if key not in circ_coeff_map:
                            circ_coeff_map[key] = len(floater_hydro_cdN) + 1
                            floater_hydro_cdN = np.append(floater_hydro_cdN, cd_i)
                            floater_hydro_caN = np.append(floater_hydro_caN, ca_i)
                            floater_hydro_cpN = np.append(floater_hydro_cpN, cp_i)
                        hycoid[i] = circ_coeff_map[key]
                        hycoid_rect[i] = 0  # not used in HYDROMEMBERCOEFF_RECT for circ members
            else:
                # Monopile path has no rectangular-member table; keep placeholders
                # because later shared assignments expect these arrays to exist.
                elem_is_rect = np.zeros(n_members, dtype=bool)
                hycoid_rect = np.zeros(n_members, dtype=np.int_)
                if qb_vt['QBladeOcean']['override_morison_coefficients']:
                    # For fixed-bottom we currently keep one constant coefficient per member.
                    # The member is monopile, so we use the first entry in the normalized pair.
                    cd0 = float(qb_vt['QBladeOcean']['HydroCdN']['monopile'][0])
                    ca0 = float(qb_vt['QBladeOcean']['HydroCaN']['monopile'][0])
                    cp0 = float(qb_vt['QBladeOcean']['HydroCpN']['monopile'][0])
                    floater_hydro_cdN = np.array([cd0], dtype=float)
                    floater_hydro_caN = np.array([ca0], dtype=float)
                    floater_hydro_cpN = np.array([cp0], dtype=float)
                    nfloater_hydro_coeffs = floater_hydro_cdN.shape[0]
                    hycoid = np.ones(n_members, dtype=np.int_)
                else:
                    hycoid = np.zeros(n_members, dtype=np.int_)
            qb_vt['QBladeOcean']['HyCoID'] = hycoid
            qb_vt['QBladeOcean']['HyCoID_rect'] = hycoid_rect
            if modopt['flags']['floating']:
                nfloater_hydro_coeffs = floater_hydro_cdN.shape[0]
            # SUBMEMBERS HyCoID offset is deferred until after mooring coefficients are
            # concatenated (ncoefficients). Store raw hycoid_rect (1-based within rect table)
            # for now; the final shift is applied after the Hydrodynamic Coefficients block.
            hycoid_submem = np.where(elem_is_rect, hycoid_rect, hycoid).astype(np.int_)
            qb_vt['QBladeOcean']['HyCoID_submem'] = hycoid_submem

            qb_vt['QBladeOcean']['NJoints'] = n_joints
            qb_vt['QBladeOcean']['JointID'] = ijoints
            qb_vt['QBladeOcean']['Jointxi'] = joints_xyz[:,0]
            qb_vt['QBladeOcean']['Jointyi'] = joints_xyz[:,1]
            qb_vt['QBladeOcean']['Jointzi'] = joints_xyz[:,2]

            # Split elements into circular and rectangular.  Circular elements get ElemIDs
            # 1..n_circ; rectangular elements get (n_circ+1)..(n_circ+n_rect).  This ensures
            # unique, contiguous IDs across SUBELEMENTSRIGID and SUBELEMENTSRIGID_RECT.
            n_circ_elems = int(np.sum(~elem_is_rect))
            n_rect_elems = int(np.sum(elem_is_rect))
            new_elm_ids = np.zeros(n_members, dtype=np.int_)
            if n_circ_elems > 0:
                new_elm_ids[~elem_is_rect] = np.arange(1, n_circ_elems + 1, dtype=np.int_)
            if n_rect_elems > 0:
                new_elm_ids[elem_is_rect] = np.arange(n_circ_elems + 1, n_circ_elems + n_rect_elems + 1, dtype=np.int_)

            if not 'NElements' in qb_vt['QBladeOcean']: # if flexible members were defined we don't want to assign rigid members as well, #TODO: should both be possible?
                if n_circ_elems > 0:
                    circ_elem_ids = np.arange(1, n_circ_elems + 1, dtype=np.int_)
                    qb_vt['QBladeOcean']['NElementsRigid'] = circ_elem_ids
                    qb_vt['QBladeOcean']['ElemID']         = circ_elem_ids
                    qb_vt['QBladeOcean']['DIAMETER']       = d_coarse[~elem_is_rect]
                    qb_vt['QBladeOcean']['MASSD']          = np.ones(n_circ_elems) * 0.0001
            if n_rect_elems > 0:
                rect_elem_ids = np.arange(n_circ_elems + 1, n_circ_elems + n_rect_elems + 1, dtype=np.int_)
                qb_vt['QBladeOcean']['NElementsRigidRect'] = rect_elem_ids
                qb_vt['QBladeOcean']['ElemID_rect']        = rect_elem_ids
                qb_vt['QBladeOcean']['SIDE_A']             = side_a_coarse[elem_is_rect]
                qb_vt['QBladeOcean']['SIDE_B']             = side_b_coarse[elem_is_rect]
                qb_vt['QBladeOcean']['DIAMETER_rect']      = diam_rect_coarse[elem_is_rect]
                qb_vt['QBladeOcean']['MASSD_rect']         = np.ones(n_rect_elems) * 0.0001
                # Per-element HyCoID for rectangular members (indexes into HYDROMEMBERCOEFF_RECT)
                qb_vt['QBladeOcean']['HyCoID_rect_elem']   = hycoid_rect[elem_is_rect]
                n_rect_coeffs = floater_hydro_rect_cdNx.shape[0]
                qb_vt['QBladeOcean']['HydroCdNx'] = floater_hydro_rect_cdNx
                qb_vt['QBladeOcean']['HydroCaNx'] = floater_hydro_rect_caNx
                qb_vt['QBladeOcean']['HydroCpNx'] = floater_hydro_rect_cpNx
                qb_vt['QBladeOcean']['HydroCdNy'] = floater_hydro_rect_cdNy
                qb_vt['QBladeOcean']['HydroCaNy'] = floater_hydro_rect_caNy
                qb_vt['QBladeOcean']['HydroCpNy'] = floater_hydro_rect_cpNy
                qb_vt['QBladeOcean']['CoeffID_rect'] = np.arange(n_rect_coeffs, dtype=np.int_) + 1  # offset applied after mooring
                qb_vt['QBladeOcean']['MCFC_rect']    = np.ones(n_rect_coeffs, dtype=np.int_) * qb_vt['QBladeOcean']['MCFC']

            qb_vt['QBladeOcean']['NSubMembers'] = n_members
            qb_vt['QBladeOcean']['MemID'] = imembers
            qb_vt['QBladeOcean']['Jnt1ID'] = N1
            qb_vt['QBladeOcean']['Jnt2ID'] = N2
            qb_vt['QBladeOcean']['ElmID'] = new_elm_ids
            qb_vt['QBladeOcean']['ElmRot'] = np.zeros_like(imembers)

            # Build HYDROJOINTCOEFF arrays from CdEnd/CaEnd geometry fields.
            # End joints use CdEnd/CaEnd from the geometry yaml if provided, else zero.
            CdA_arr = np.zeros(n_joints)
            CaA_arr = np.zeros(n_joints)
            CpA_arr = np.zeros(n_joints)
            warned_potflow_joint_ca = False
            wt_fp_member_by_name = {}
            if n_floating_members > 0:
                wt_fp_members = self.options['wt_init'].get("components", {}).get("floating_platform", {}).get("members", [])
                # Name-based lookup avoids fragile ordering assumptions between wt_init and modopt
                wt_fp_member_by_name = {m.get("name", ""): m for m in wt_fp_members}
            for k in range(n_floating_members):
                if k not in member_joint_start:
                    continue
                j1_0 = member_joint_start[k]  # 0-based index
                j2_0 = member_joint_end[k]    # 0-based index
                mem_name = modopt["floating"]["members"]["name"][k]
                member_data = wt_fp_member_by_name.get(mem_name, {})
                if qb_vt['QBladeOcean']['override_morison_coefficients']:
                    # Use schema-documented per-member axial overrides (HydroCdA/HydroCaA/HydroCpA)
                    cd_end_vals = qb_vt['QBladeOcean'].get('HydroCdA', {}).get(mem_name, [0.0, 0.0])
                    ca_end_vals = qb_vt['QBladeOcean'].get('HydroCaA', {}).get(mem_name, [0.0, 0.0])
                    cp_end_vals = qb_vt['QBladeOcean'].get('HydroCpA', {}).get(mem_name, [0.0, 0.0])
                else:
                    # Fall back to geometry CdEnd/CaEnd fields from wt_init
                    cd_end_vals = member_data.get("CdEnd", [0.0, 0.0])
                    ca_end_vals = member_data.get("CaEnd", [0.0, 0.0])
                    cp_end_vals = [0.0, 0.0]
                CdA_arr[j1_0] = float(cd_end_vals[0])
                CdA_arr[j2_0] = float(cd_end_vals[-1])
                CpA_arr[j1_0] = float(cp_end_vals[0])
                CpA_arr[j2_0] = float(cp_end_vals[-1])
                if qb_vt['QBladeOcean']['POTFLOW']:
                    if (not warned_potflow_joint_ca) and (np.abs(float(ca_end_vals[0])) > 0.0 or np.abs(float(ca_end_vals[-1])) > 0.0):
                        logger.warning(
                            "QBladeOcean: POTFLOW=True, forcing joint CaA values to 0.0 to avoid double-counting added mass with radiation terms."
                        )
                        warned_potflow_joint_ca = True
                    CaA_arr[j1_0] = 0.0
                    CaA_arr[j2_0] = 0.0
                else:
                    CaA_arr[j1_0] = float(ca_end_vals[0])
                    CaA_arr[j2_0] = float(ca_end_vals[-1])
            has_joint_coeffs = np.any(CdA_arr != 0) or np.any(CaA_arr != 0) or np.any(CpA_arr != 0)
            if has_joint_coeffs:
                qb_vt['QBladeOcean']['AxHyCoID']  = ijoints
                qb_vt['QBladeOcean']['AxHyCoJnts']= ijoints
                qb_vt['QBladeOcean']['CdA'] = CdA_arr
                qb_vt['QBladeOcean']['CaA'] = CaA_arr
                qb_vt['QBladeOcean']['CpA'] = CpA_arr                                                                      
            else:
                qb_vt['QBladeOcean']['AxHyCoID'] = np.empty(0)
            qb_vt['QBladeOcean']['IsBuoy'] = np.ones_like(imembers)*qb_vt['QBladeOcean']['IsBuoy']
            qb_vt['QBladeOcean']['MaGrID'] = np.zeros_like(imembers)
            qb_vt['QBladeOcean']['FldArea'] = np.zeros_like(imembers)
            qb_vt['QBladeOcean']['MemberName'] = members_name
           
            # Determine discretization length of the members. The length of a discretized element is set to 10% of the distance between the joints
            if not qb_vt.get('QBladeOcean', {}).get('ElmDsc'):  # if provided in the modeling_options, the user can define the discretization length
                ElmDsc = np.zeros(0)
                for i in range(len(imembers)):
                    idx1 = N1[i] - 1
                    idx2 = N2[i] - 1
                    joint_distance = np.linalg.norm(joints_xyz[idx1, :] - joints_xyz[idx2, :])  # distance between joints
                    if joint_distance < 10:
                        ElmDsc = np.append(ElmDsc, 1)
                    else:
                        ElmDsc = np.append(ElmDsc, joint_distance // 10)

                qb_vt.setdefault('QBladeOcean', {})['ElmDsc'] = ElmDsc
            else:
                qb_vt['QBladeOcean']['ElmDsc'] = qb_vt['QBladeOcean']['ElmDsc']

                
            if modopt['flags']['mooring']:
                mooropt = modopt["mooring"]
                
                # As in OpenFAST: "Creating a line type for each line, regardless of whether it is unique or not"
                n_lines = mooropt["n_lines"]
                ilines = np.arange(n_lines, dtype=np.int_) + 1
                line_names = ['line'+str(m+1) for m in range(n_lines)]
                qb_vt['QBladeOcean']['NMooLines'] = n_lines
                qb_vt['QBladeOcean']['MooID'] = ilines
                qb_vt['QBladeOcean']['MooMass'] = inputs["line_mass_density"]
                qb_vt['QBladeOcean']['MooEA'] = inputs["line_stiffness"]

                mooring_hydro_cd = inputs["line_transverse_drag"]
                mooring_hydro_ca = inputs["line_transverse_added_mass"]
                moorint_hydro_cp = np.ones(len(inputs["line_transverse_added_mass"]))
                # these two don't really exist in QBlade for Mooring Lines
                
                # Use nominal studless-chain diameter for E and I, volume diameter for hydrodynamics.
                moo_diameter = inputs['line_diameter'].copy()
                moo_diameter[np.asarray(mooropt['line_material']) == 'chain'] /= 1.8
                moo_area = np.pi * (moo_diameter / 2)**2
                moo_e = inputs["line_stiffness"] / moo_area
                moo_iy = np.pi * moo_diameter**4 / 64
                qb_vt['QBladeOcean']['MooEI'] = moo_e * moo_iy
                qb_vt['QBladeOcean']['MooDiameter'] = inputs['line_diameter']

                # Mooring members
                node_idx = {name: i for i, name in enumerate(mooropt["node_names"])}

                def qblade_connection(node_name):
                    if node_name not in node_idx:
                        raise ValueError(f'Mooring node "{node_name}" does not exist.')
                    
                    i = node_idx[node_name]
                    xyz = inputs["nodes_location_full"][i]
                    node_type = mooropt["node_type"][i]

                    if node_type == "fixed":
                        return f"GRD_{xyz[0]}_{xyz[1]}"
                    if node_type == "vessel":
                        return f"FLT_{xyz[0]}_{xyz[1]}_{xyz[2]}"

                    raise NotImplementedError(f'QBlade mooring node "{node_name}" has unsupported node_type "{node_type}".')

                con1 = [qblade_connection(node) for node in mooropt["node1"]]
                con2 = [qblade_connection(node) for node in mooropt["node2"]]
                
                ########## This is required to interpret the HEXAFLOAT ##########
                # for i, node in enumerate(mooropt['node_names']): 
                #     row = inputs['nodes_location_full'][i]
                #     if node in qb_vt['QBladeOcean']['Tendon_A']:
                #         con1.append(f"FLT_{row[0]}_{row[1]}_{row[2]}")
                #     elif node in qb_vt['QBladeOcean']['Tendon_B']:
                #         con2.append(f"FLT_{row[0]}_{row[1]}_{row[2]}")
                #         n_lines += 1
                #         qb_vt['QBladeOcean']['MooID'] = np.append(qb_vt['QBladeOcean']['MooID'],qb_vt['QBladeOcean']['MooID'][-1])

                qb_vt['QBladeOcean']['NMooMembers'] = n_lines
                qb_vt['QBladeOcean']['CONN_1'] = con1
                qb_vt['QBladeOcean']['CONN_2'] = con2
                qb_vt['QBladeOcean']['MooLength'] = inputs['unstretched_length']
                if self.mooring_fatigue_active:
                    qb_vt['QBladeOcean']['MOO_Sensors_RelPos'] = sorted(
                        set(self.qblade_fatigue_stations_by_line.ravel().tolist())
                    )
                qb_vt['QBladeOcean']['MooHyCoID'] = 1 + np.arange(n_lines+len(mooring_hydro_cd)) + nfloater_hydro_coeffs # the mooring coefficients are listed below the floater coefficients
                qb_vt['QBladeOcean']['MooIsBuoy'] = np.ones(n_lines).astype(int)
                qb_vt['QBladeOcean']['MooMaGrID'] = np.zeros(n_lines).astype(int)
                qb_vt['QBladeOcean']['MooName'] = line_names

                 ########## This is required to interpret the HEXAFLOAT ##########
                # qb_vt['QBladeOcean']['MooLength'] = np.append(inputs['unstretched_length'],qb_vt['QBladeOcean']['Tendon_lengths'])
                # qb_vt['QBladeOcean']['MooName'] = np.append(line_names,qb_vt['QBladeOcean']['Tendon_names'])                
           
            # Hydrodynamic Coeffficents 
            try:
                ncoefficients = np.concatenate((floater_hydro_cdN, mooring_hydro_cd), axis=0).shape[0]
                qb_vt['QBladeOcean']['HydroCdN'] = np.concatenate((floater_hydro_cdN, mooring_hydro_cd), axis=0)
                qb_vt['QBladeOcean']['HydroCaN'] =  np.concatenate((floater_hydro_caN, mooring_hydro_ca), axis=0)
                qb_vt['QBladeOcean']['HydroCpN'] =  np.concatenate((floater_hydro_cpN, moorint_hydro_cp), axis=0)
            except NameError:
                ncoefficients = floater_hydro_cdN.shape[0]
                qb_vt['QBladeOcean']['HydroCdN'] = floater_hydro_cdN
                qb_vt['QBladeOcean']['HydroCaN'] = floater_hydro_caN
                qb_vt['QBladeOcean']['HydroCpN'] = floater_hydro_cpN
            icoefficients = np.arange(ncoefficients, dtype=np.int_) + 1
            qb_vt['QBladeOcean']['CoeffID']  =  icoefficients
            qb_vt['QBladeOcean']['MCFC']     =  np.ones(ncoefficients, dtype=np.int_)*qb_vt['QBladeOcean']['MCFC']
            # Apply final offset to rect CoeffIDs and SUBMEMBERS HyCoID now that ncoefficients is known.
            if 'CoeffID_rect' in qb_vt['QBladeOcean']:
                qb_vt['QBladeOcean']['CoeffID_rect'] += ncoefficients
                hycoid_r = qb_vt['QBladeOcean']['HyCoID_rect']
                qb_vt['QBladeOcean']['HyCoID_submem'] = np.where(
                    hycoid_r > 0,
                    hycoid_r + ncoefficients,
                    qb_vt['QBladeOcean']['HyCoID_submem']
                ).astype(np.int_)
        
        # Tower inputs for rigid simulations
        if qb_vt['Turbine']['NOSTRUCTURE']:
            qb_vt['Turbine']['ROTORCONE'] = round(inputs['cone'][0], precision) 
            qb_vt['Turbine']['SHAFTTILT'] = round(inputs['tilt'][0], precision)
            qb_vt['Turbine']['OVERHANG']  = round(inputs['overhang'][0], precision)
            qb_vt['Turbine']['TOWERHEIGHT'] = inputs['hub_height'][0] # without CHRONO the tower top height is equivalent to the hub height
            qb_vt['Turbine']['TOWERTOPRAD'] = twr_aero_d_sections[-1]/2
            qb_vt['Turbine']['TOWERBOTRAD'] = twr_aero_d_sections[0]/2
            qb_vt['Turbine']['TOWERDRAG']   = qb_vt['Tower']['CD'].mean()

        ## Set initial conditions if not fully defined in the modeling file. Fully Defined means (len(wind_reference) = len(INITIAL_PITCH) = len(RPMPRESCRIBED))

        # Determine if we run steady or unsteady wind and take the respective input from the modeling options
        if qb_vt['QSim']['WNDTYPE'] == 1:
            cases = len(qb_vt['QTurbSim']['URef'])
            wind_reference = qb_vt['QTurbSim']['URef']

            # Also set some default values to make TurbSim not crash in case the user didn't provide them
            hubht = float(inputs['hub_height'][0])
            PLExp = float(inputs['shearExp'])
            if qb_vt['QTurbSim']['IECturbc'] == '':
                qb_vt['QTurbSim']['IECturbc'] = discrete_inputs['turbulence_class'] # use windIO input if not set by user
            if qb_vt['QTurbSim']['RefHt'] == 0.0:
                qb_vt['QTurbSim']['RefHt'] = hubht
            if qb_vt['QTurbSim']['HubHt'] == 0.0:
                qb_vt['QTurbSim']['HubHt'] = hubht
            if qb_vt['QTurbSim']['GridHeight'] == 0.0:
                qb_vt['QTurbSim']['GridHeight'] = 2. * hubht - 1.e-3
            if qb_vt['QTurbSim']['GridWidth'] == 0.0:
                qb_vt['QTurbSim']['GridWidth'] = 2. * hubht - 1.e-3
            if PLExp < 0:
                qb_vt['QTurbSim']['PLExp'] = PLExp
            if qb_vt['QTurbSim']['PLExp'] < 0:
                qb_vt['QTurbSim']['PLExp'] = 'default'
            if  qb_vt['QTurbSim']['AnalysisTime'] < qb_vt['QSim']['TMax']:
                qb_vt['QTurbSim']['AnalysisTime'] = qb_vt['QSim']['TMax'] 
            if qb_vt['QTurbSim']['usableTimeLabel'] < 0:
                qb_vt['QTurbSim']['usableTimeLabel'] = qb_vt['QTurbSim']['AnalysisTime']
            
            if len(qb_vt['QTurbSim']['URef']) > len(qb_vt['QTurbSim']['RandSeed1']):
                missing_count = len(qb_vt['QTurbSim']['URef']) - len(qb_vt['QTurbSim']['RandSeed1'])
                new_random_seeds = [random.randint(-2147483648, 2147483647) for _ in range(missing_count)]
                qb_vt['QTurbSim']['RandSeed1'].extend(new_random_seeds)

        else:
            cases = len(qb_vt['QSim']['MEANINF'])
            wind_reference = qb_vt['QSim']['MEANINF']

        if len(wind_reference) != len(qb_vt['QSim']['RPMPRESCRIBED']) or len(wind_reference) != len(qb_vt['QSim']['INITIAL_PITCH']):
            automatic_init_conditions = True 
            qb_vt['QSim']['RPMPRESCRIBED'] = []
            qb_vt['QSim']['INITIAL_PITCH'] = []
            logger.warning("WARNING: The input arrays for wind speed, initial rpm and pitch don't have the same length! Automatic values for 'RPMPRESCRIBED' and 'INITIAL_PITCH' are set")
        else:
            automatic_init_conditions = False

        # Only show warnings for these two once to not overload the user
        warned_yaw = False 
        warned_azimuth = False 
        for idx, u_ref in enumerate(wind_reference):
            # We have initial conditions from WISDEM
            if ('U' in inputs) and ('Omega' in inputs) and ('pitch' in inputs) and automatic_init_conditions:
                qb_vt['QSim']['RPMPRESCRIBED'].append(np.interp(u_ref, inputs['U'], inputs['Omega']))
                qb_vt['QSim']['INITIAL_PITCH'].append(np.interp(u_ref, inputs['U'], inputs['pitch']))
            elif automatic_init_conditions:
                qb_vt['QSim']['RPMPRESCRIBED'].append(qb_vt['DISCON_in']['PC_RefSpd'] * 30 / np.pi / qb_vt['Main']['GBRATIO'])
                qb_vt['QSim']['INITIAL_PITCH'].append(15)
                
            if not warned_yaw and len(qb_vt['QSim']['INITIAL_YAW']) != len(wind_reference):
                qb_vt['QSim']['INITIAL_YAW'] = np.zeros_like(wind_reference)
                logger.warning("WARNING: The input arrays for wind speed and 'INITIAL_YAW' don't have the same length. INITIAL_YAW is set to zero for each wind speed")
                warned_yaw = True

            if not warned_azimuth and len(qb_vt['QSim']['INITIAL_AZIMUTH']) != len(wind_reference):
                qb_vt['QSim']['INITIAL_AZIMUTH'] = np.zeros_like(wind_reference)
                logger.warning("WARNING: The input arrays for wind speed and 'INITIAL_AZIMUTH' don't have the same length. INITIAL_AZIMUTH is set to zero for each wind speed")
                warned_azimuth = True 
        
        if qb_vt['QSim']['FILTERFILE'] == '' or qb_vt['QSim']['FILTERFILE'].lower() == 'none':
            qb_vt['QSim']['FILTERFILE'] = os.path.join('QB_FILTERFILE.txt')

        return qb_vt

    def run_QBLADE(self, inputs, discrete_inputs, qb_vt):
        modopt          = self.options['modeling_options']
        # QBLADE_DLL_PATH, if set, overrides modeling_options so the same yaml
        # can be shared across machines without each contributor hardcoding
        # their own local QBlade install path.
        path2qb_dll     = os.environ.get(
            'QBLADE_DLL_PATH',
            modopt['General']['qblade_configuration']['path2qb_dll'],
        )
        if not path2qb_dll or path2qb_dll.lower() == 'none':
            raise ValueError(
                "QBlade is active (QBlade.flag=True) but no QBlade shared library "
                "path is configured. Set modeling_options['General']"
                "['qblade_configuration']['path2qb_dll'] in your modeling-options "
                "yaml, or set the QBLADE_DLL_PATH environment variable to your "
                "local QBlade .dll/.so path."
            )
        self.qb_vt = qb_vt
        
        dlc_generator = None # Do this to avoid error when no DLCs are generated

        if qb_vt['QSim']['DLCGenerator']:
            modopt = self.options['modeling_options']
            DLCs = modopt['DLC_driver']['DLCs']
            # Initialize the DLC generator
            cut_in = float(inputs['V_cutin'])
            cut_out = float(inputs['V_cutout'])
            rated = float(inputs['Vrated'])
            ws_class = discrete_inputs['turbine_class']
            wt_class = discrete_inputs['turbulence_class']
            hub_height = float(inputs['hub_height'])
            rotorD = float(inputs['Rtip'])*2.
            PLExp = float(inputs['shearExp'])
            fix_wind_seeds = modopt['DLC_driver']['fix_wind_seeds']
            fix_wave_seeds = modopt['DLC_driver']['fix_wave_seeds']
            metocean = modopt['DLC_driver']['metocean_conditions']

            U_interp = inputs['U']
            pitch_interp = inputs['pitch']
            rot_speed_interp = inputs['Omega']
            Ct_aero_interp = inputs['Ct_aero']

            # Makes life easier in post-processing
            self.qb_vt['QTurbSim']['URef']  = DLCs[0]['wind_speed']
            self.qb_vt['QSim']['STOREFROM'] = DLCs[0]['transient_time']
            # Necessary to make SIL run the appropriate number of timesteps
            self.qb_vt['QSim']['TMax'] = DLCs[0]['analysis_time'] + DLCs[0]['transient_time']
            
            tau1_const_interp = np.zeros_like(Ct_aero_interp)
            for i in range(len(Ct_aero_interp)):
                a = 1. / 2. * (1. - np.sqrt(1. - np.min([Ct_aero_interp[i],1])))    # don't allow Ct_aero > 1
                tau1_const_interp[i] = 1.1 / (1. - 1.3 * np.min([a, 0.5])) * inputs['Rtip'][0] / U_interp[i]

            initial_condition_table = {}
            initial_condition_table['U'] = U_interp
            initial_condition_table['pitch_initial'] = pitch_interp
            initial_condition_table['rot_speed_initial'] = rot_speed_interp
            initial_condition_table['Ct_aero'] = Ct_aero_interp
            initial_condition_table['tau1_const'] = tau1_const_interp

            dlc_generator = DLCGenerator(
                cut_in, 
                cut_out, 
                rated, 
                ws_class, 
                wt_class, 
                fix_wind_seeds, 
                fix_wave_seeds, 
                metocean, 
                modopt['DLC_driver'],
                initial_condition_table,
                )
        
            # Generate cases from user inputs
            for i_DLC in range(len(DLCs)):
                DLCopt = DLCs[i_DLC]
                dlc_generator.generate(DLCopt['DLC'], DLCopt)

            self._select_dlc_cases(dlc_generator)
            
            # Initialize parametric inputs
            WindFile_type = np.zeros(dlc_generator.n_cases, dtype=int)
            WindFile_name = [''] * dlc_generator.n_cases

            self.TMax = np.zeros(dlc_generator.n_cases)
            self.TStart = np.zeros(dlc_generator.n_cases)

            wind_generator = copy.deepcopy(dlc_generator)
            for i_case in range(wind_generator.n_cases):
                if wind_generator.cases[i_case].turbulent_wind:
                    # Assign values common to all DLCs
                    # Wind turbulence class
                    if wind_generator.cases[i_case].IECturbc > 0 or wind_generator.cases[i_case].label == 'Custom' and wind_generator.cases[i_case].IECturbc == 0:    # TurbSim TI is in percent
                        wind_generator.cases[i_case].IECturbc = str(wind_generator.cases[i_case].IECturbc)
                        wind_generator.cases[i_case].IEC_WindType = 'NTM'        # must use NTM for custom TI
                    else:
                        wind_generator.cases[i_case].IECturbc = wt_class
                    # Reference height for wind speed
                    if not wind_generator.cases[i_case].RefHt:   # default RefHt is 0, use hub_height if not set
                        wind_generator.cases[i_case].RefHt = hub_height
                    # Center of wind grid (TurbSim confusingly calls it HubHt)
                    if not wind_generator.cases[i_case].HubHt:   # default HubHt is 0, use hub_height if not set
                        wind_generator.cases[i_case].HubHt = hub_height

                    if not wind_generator.cases[i_case].GridHeight:   # default GridHeight is 0, use hub_height if not set
                        wind_generator.cases[i_case].GridHeight =  2. * hub_height - 1.e-3

                    if not wind_generator.cases[i_case].GridWidth:   # default GridWidth is 0, use hub_height if not set
                        wind_generator.cases[i_case].GridWidth =  2. * hub_height - 1.e-3

                    # Power law exponent of wind shear
                    if wind_generator.cases[i_case].PLExp < 0:    # use PLExp based on environment options (shear_exp), otherwise use custom DLC PLExp
                        wind_generator.cases[i_case].PLExp = PLExp
                    # Length of wind grids
                    wind_generator.cases[i_case].AnalysisTime = wind_generator.cases[i_case].total_time
            
            for i_case in range(wind_generator.n_cases):
                WindFile_type[i_case] , WindFile_name[i_case] = generate_wind_files(
                        wind_generator, self.QBLADE_namingOut, self.wind_directory, rotorD, hub_height, self.turbsim_exe, i_case, generate_for_qblade=True)
            
            script_path = os.path.join(weis_dir, 'weis', 'aeroelasticse', 'QTurbSim.py')  # Path to the TurbSim runner script      
            wind_directory = self.wind_directory    
            number_of_workers = modopt['General']['qblade_configuration']['number_of_workers']

            # Prepare command
            turbsim_params = [
                wind_directory,
                str(number_of_workers),
            ]

            cmd = ['python', script_path] + turbsim_params

            # Run TurbSim
            subprocess.run(cmd, check=True)

            # Parameteric inputs
            case_name = []
            case_list = []
            for i_case, case_inputs in enumerate(dlc_generator.qblade_case_inputs):
                # Generate case list for DLC i
                dlc_label = DLCs[i_case]['DLC']
                case_list_i, case_name_i = CaseGen_General(case_inputs, self.QBLADE_runDirectory, self.QBLADE_InputFile, filename_ext=f'_DLC{dlc_label}_{i_case}')
                # Add DLC to case names
                case_name_i = [f'DLC{dlc_label}_{i_case}_{cni}' for cni in case_name_i]
                
                # Extend lists of cases
                case_list.extend(case_list_i)
                case_name.extend(case_name_i)

            # Apply wind files to case_list (this info will be in combined case matrix, but not individual DLCs)
            for case_i, wt, wf in zip(case_list,WindFile_type,WindFile_name):
                # TODO: not sure if we need this in QBlade but is helpful to define the wind type
                case_i[('QSim','WNDTYPE')] = wt
                case_i[('QTurbSim','TurbSimInp')] = wf
                
                # case_i[('QTurbSim','FileName_BTS')] = wf

            # Save some case info
            self.TMax = [c.total_time for c in dlc_generator.cases]
            self.TStart = [c.transient_time for c in dlc_generator.cases]
            dlc_label = [c.label for c in dlc_generator.cases]
            
            if len(case_name) != dlc_generator.n_cases:
                raise RuntimeError(f"Generated {len(case_name)} QBlade case names for {dlc_generator.n_cases} global DLC cases.")
            self._register_qblade_cases(case_name)

            # Merge various cases into single case matrix
            case_df = pd.DataFrame(case_list)
            case_df.index = case_name
            # Add case name, global ID and dlc label to front for readability
            case_df.insert(0,'DLC',dlc_label)
            case_df.insert(0,'global_case_id',np.arange(dlc_generator.n_cases))
            case_df.insert(0,'case_name',case_name)
            case_df['environment_index'] = [getattr(case, 'environment_index', -1) for case in dlc_generator.cases]
            case_df['analysis_type'] = [getattr(case, 'analysis_type', '') for case in dlc_generator.cases]
            case_df['probability'] = [case.probability for case in dlc_generator.cases]
            case_df['wave_seed'] = [getattr(case, 'wave_seed', case.wave_seed1) for case in dlc_generator.cases]
            text_table = case_df.to_string(index=False)

            self.write_QBLADE_DLCGenerator(qb_vt, inputs, discrete_inputs,case_list,case_name)

            # Write the text table to a yaml, text file
            write_yaml(case_df.to_dict(),os.path.join(self.QBLADE_runDirectory,'case_matrix_combined.yaml'))
            with open(os.path.join(self.QBLADE_runDirectory,'case_matrix_combined.txt'), 'w') as file:
                file.write(text_table)

        elif qb_vt['QSim']['WNDTYPE'] == 1:
            script_path = os.path.join(weis_dir, 'weis', 'aeroelasticse', 'QTurbSim.py')  # Path to the TurbSim runner script
            wind_directory = self.wind_directory       
            number_of_workers = modopt['General']['qblade_configuration']['number_of_workers']                                        

            turbsim_params = [
                wind_directory,
                str(number_of_workers),
            ]
            cmd = ['python', script_path] + turbsim_params
            # Run TurbSim
            subprocess.run(cmd, check=True)

               
        qblade                      = qbwrap.QBladeWrapper()
        qblade.QBlade_dll           = os.path.join(weis_dir,path2qb_dll)
        qblade.QBLADE_runDirectory  = self.QBLADE_runDirectory
        qblade.QBLADE_namingOut     = self.QBLADE_namingOut
        qblade.case_names           = tuple(self._qblade_case_name_to_id)
        qblade.qb_vt                = self.qb_vt
        qblade.qb_inumber           = self.qb_inumber 
        qblade.cl_devices            = modopt['General']['qblade_configuration']['cl_devices']
        qblade.cl_group_size        = modopt['General']['qblade_configuration']['cl_group_size']
        qblade.number_of_workers    = modopt['General']['qblade_configuration']['number_of_workers']
        qblade.no_structure         = modopt['QBlade']['Turbine']['NOSTRUCTURE']
        qblade.store_qprs           = modopt['General']['qblade_configuration']['store_qprs']
        qblade.out_file_format      = modopt['General']['qblade_configuration']['out_file_format']
        qblade.delete_out_files     = modopt['General']['qblade_configuration']['delete_out_files']
        
        qblade.channels = self.output_channels()
        magnitude_channels = dict( qbwrap.magnitude_channels_default )
        fatigue_channels =  dict( qbwrap.fatigue_channels_default )

        if not modopt['QBlade']['from_qblade']:
            ## TODO: This entire section must be redone to be compatible with QBlade!! - leads to many NaN's at the moment
            for u in ['U','L']:
                blade_fatigue_root = FatigueParams(load2stress=1.0,
                                                lifetime=inputs['lifetime'],
                                                slope=inputs[f'blade_spar{u}_wohlerexp'],
                                                ult_stress=1e-3*inputs[f'blade_spar{u}_ultstress'],
                                                S_intercept=1e-3*inputs[f'blade_spar{u}_wohlerA'])
                blade_fatigue_te = FatigueParams(load2stress=1.0,
                                                lifetime=inputs['lifetime'],
                                                slope=inputs[f'blade_te{u}_wohlerexp'],
                                                ult_stress=1e-3*inputs[f'blade_te{u}_ultstress'],
                                                S_intercept=1e-3*inputs[f'blade_te{u}_wohlerA'])
                
                for k in range(1,self.n_blades+1):
                    blade_root_Fz = blade_fatigue_root.copy()
                    blade_root_Fz.load2stress = inputs[f'blade_root_spar{u}_load2stress'][2]
                    fatigue_channels[f'RootSpar{u}_Fzb{k}'] = blade_root_Fz
                    magnitude_channels[f'RootSpar{u}_Fzb{k}'] = [f'Z_b Root For. BLD_{k}']

                    blade_root_Mx = blade_fatigue_root.copy()
                    blade_root_Mx.load2stress = inputs[f'blade_root_spar{u}_load2stress'][3]
                    fatigue_channels[f'RootSpar{u}_Mxb{k}'] = blade_root_Mx
                    magnitude_channels[f'RootSpar{u}_Mxb{k}'] = [f'X_b RootBend. Mom. BLD_{k}']

                    blade_root_My = blade_fatigue_root.copy()
                    blade_root_My.load2stress = inputs[f'blade_root_spar{u}_load2stress'][4]
                    fatigue_channels[f'RootSpar{u}_Myb{k}'] = blade_root_My
                    magnitude_channels[f'RootSpar{u}_Myb{k}'] = [f'Y_b RootBend. Mom. BLD_{k}']

                    blade_maxc_Fz = blade_fatigue_te.copy()
                    blade_maxc_Fz.load2stress = inputs[f'blade_maxc_te{u}_load2stress'][2]
                    fatigue_channels[f'Spn2te{u}_FLzb{k}'] = blade_maxc_Fz
                    magnitude_channels[f'Spn2te{u}_FLzb{k}'] = [f'Z_l For. BLD_{k} pos 0.200']

                    blade_maxc_Mx = blade_fatigue_te.copy()
                    blade_maxc_Mx.load2stress = inputs[f'blade_maxc_te{u}_load2stress'][3]
                    fatigue_channels[f'Spn2te{u}_MLxb{k}'] = blade_maxc_Mx
                    magnitude_channels[f'Spn2te{u}_MLxb{k}'] = [f'X_l Mom. BLD_{k} pos 0.200']

                    blade_maxc_My = blade_fatigue_te.copy()
                    blade_maxc_My.load2stress = inputs[f'blade_maxc_te{u}_load2stress'][4]
                    fatigue_channels[f'Spn2te{u}_MLyb{k}'] = blade_maxc_My
                    magnitude_channels[f'Spn2te{u}_MLyb{k}'] = [f'Y_l Mom. BLD_{k} pos 0.200']
            
            # Low speed shaft fatigue
            # Convert ultstress and S_intercept values to kPa with 1e-3 factor # 
            lss_fatigue = FatigueParams(load2stress=1.0,
                                        lifetime=inputs['lifetime'],
                                        slope=inputs['lss_wohlerexp'],
                                        ult_stress=1e-3*inputs['lss_ultstress'],
                                        S_intercept=1e-3*inputs['lss_wohlerA'])        
            for s in ['Ax','Sh']:
                sstr = 'axial' if s=='Ax' else 'shear'
                for ik, k in enumerate(['F','M']):
                    for ix, x in enumerate(['x','yz']):
                        idx = 3*ik+ix
                        lss_fatigue_ii = lss_fatigue.copy()
                        lss_fatigue_ii.load2stress = inputs[f'lss_{sstr}_load2stress'][idx]
                        fatigue_channels[f'LSShft{s}{k}{x}a'] = lss_fatigue_ii
                        if ix==0:
                            magnitude_channels[f'LSShft{s}{k}{x}a'] = ['X_s For. Shaft Const.'] if ik==0 else ['Aero. LSS Torque']
                        else:
                            magnitude_channels[f'LSShft{s}{k}{x}a'] = ['Y_h For. Hub Const.', 'Z_h For. Hub Const.'] if ik==0 else ['Y_h Mom. Hub Const.', 'Z_h Mom. Hub Const.'] # TODO: Equivalent sensors in QBlade are required

            # Fatigue at the tower base
            # Convert ultstress and S_intercept values to kPa with 1e-3 factor
            tower_fatigue_base = FatigueParams(load2stress=1.0,
                                               lifetime=inputs['lifetime'],
                                               slope=inputs['tower_wohlerexp'][0],
                                               ult_stress=1e-3*inputs['tower_ultstress'][0],
                                               S_intercept=1e-3*inputs['tower_wohlerA'][0])
            for s in ['Ax','Sh']:
                sstr = 'axial' if s=='Ax' else 'shear'
                for ik, k in enumerate(['For','Mom']):
                    for ix, x in enumerate(['Z','XY']):
                        idx = 3*ik+2*ix
                        tower_fatigue_ii = tower_fatigue_base.copy()
                        tower_fatigue_ii.load2stress = inputs[f'tower_{sstr}_load2stress'][0,idx]
                        fatigue_channels[f'TwrBs{s}{k}{x}t'] = tower_fatigue_ii
                        # magnitude_channels[f'TwrBs{s}{k}{x}t'] = [f'TwrBs{k}{x}t'] if x=='Z' else [f'TwrBs{k}xt', f'TwrBs{k}yt']
                        magnitude_channels[f'TwrBs{s}{k}{x}t'] = [f'{x}_tb {k}. TWR Bot. Constr.'] if x=='Z' else [f'X_tb {k}. TWR Bot. Constr.', f'Y_tb {k}. TWR Bot. Constr.']

            # Fatigue at monopile base (mudline)
            if modopt['flags']['monopile']:
                monopile_fatigue_base = FatigueParams(load2stress=1.0,
                                                      lifetime=inputs['lifetime'],
                                                      slope=inputs['monopile_wohlerexp'][0],
                                                      ult_stress=inputs['monopile_ultstress'][0],
                                                      S_intercept=inputs['monopile_wohlerA'][0])
                for s in ['Ax','Sh']:
                    sstr = 'axial' if s=='Ax' else 'shear'
                    for ik, k in enumerate(['For','Mom']):
                        for ix, x in enumerate(['Z','XY']):
                            idx = 3*ik+2*ix
                            monopile_fatigue_ii = monopile_fatigue_base.copy()
                            monopile_fatigue_ii.load2stress = inputs[f'monopile_{sstr}_load2stress'][0,idx]
                            fatigue_channels[f'M1N1{s}{k}K{x}e'] = monopile_fatigue_ii
                            # magnitude_channels[f'M1N1{s}{k}K{x}e'] = [f'M1N1{k}K{x}e'] if x=='z' else [f'M1N1{k}Kxe', f'M1N1{k}Kye']
                            magnitude_channels[f'M1N1{s}{k}K{x}e'] = [f'{x}_l {k}. SUB_member_0 pos 0.000'] if x=='Z' else [f'X_l {k}. SUB_member_0 pos 0.000', f'Y_l {k}. SUB_member_0 pos 0.000']

            # X_l For. SUB_member_{member-1} pos {rel_member_pos:.3f}
            qblade.fatigue_channels   = fatigue_channels
            qblade.magnitude_channels = magnitude_channels
            self.la = LoadsAnalysis(
                outputs=[],
                magnitude_channels=magnitude_channels,
                fatigue_channels=fatigue_channels,
            )
            self.magnitude_channels = magnitude_channels

        summary_stats, extreme_table, DELs, Damage, chan_time = qblade.run_qblade_cases()
        self._qblade_result_names = tuple(qblade.result_names)
        if len(self._qblade_result_names) != len(chan_time):
            raise RuntimeError("QBlade wrapper returned inconsistent result-name/time-series counts.")

        return summary_stats, extreme_table, DELs, Damage, chan_time, dlc_generator

    def run_TurbSim(self, qb_vt):
        self.qb_vt = qb_vt

        for idx in np.arange(len(qb_vt['QTurbSim']['URef'])):
            # add apendix based on wind speed to the file name
            QBLADE_namingOut_appendix = f'_{idx}'
            wind_directory = os.path.join(self.QBLADE_runDirectory, self.QBLADE_namingOut + QBLADE_namingOut_appendix, 'wind')
            wrapper = Turbsim_wrapper()
            wrapper.run_dir = wind_directory
            wrapper.turbsim_exe = shutil.which('turbsim')
            wrapper.turbsim_input = self.QBLADE_namingOut + QBLADE_namingOut_appendix + '.inp'
            wrapper.execute()

    def output_channels(self):

        modopt = self.options['modeling_options']       

        bld_1_stations = self.qb_vt['Main']['BLD_1']
        bld_2_stations = self.qb_vt['Main']['BLD_2']
        bld_3_stations = self.qb_vt['Main']['BLD_3']
        twr_stations = self.qb_vt['Main']['TWR']
        # Validate that all required stations are provided.
        # pCrunch relies on station data to function correctly, so this ensures 
        # no mandatory inputs are missing before proceeding.
        try:
            self.validate_stations(bld_1_stations, "BLD_1")
            self.validate_stations(bld_2_stations, "BLD_2")
            self.validate_stations(bld_3_stations, "BLD_3")
            self.validate_stations(twr_stations, "TWR")
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(1)
        
        if not self.qb_vt['Turbine']['NOSTRUCTURE']:
            
            channels_out = []

            channels_out += ["Time [s]"]
            # Add distributed blade and tower stations
            for bld_station in zip(bld_1_stations, bld_2_stations, bld_3_stations):
                # blade 1
                channels_out += [f'Z_l For. BLD_1 pos {bld_station[0]:.3f} [N]']
                channels_out += [f'X_l Mom. BLD_1 pos {bld_station[0]:.3f} [Nm]']
                channels_out += [f'Y_l Mom. BLD_1 pos {bld_station[0]:.3f} [Nm]']
                channels_out += [f'Angle of Attack BLD_1 pos {bld_station[0]:.3f} [deg]']
                channels_out += [f'X_b For. BLD_1 pos {bld_station[0]:.3f} [N]']
                channels_out += [f'Y_b For. BLD_1 pos {bld_station[0]:.3f} [N]']
                channels_out += [f'Z_b For. BLD_1 pos {bld_station[0]:.3f} [N]']
                channels_out += [f'X_b Mom. BLD_1 pos {bld_station[0]:.3f} [Nm]']
                channels_out += [f'Y_b Mom. BLD_1 pos {bld_station[0]:.3f} [Nm]']
                channels_out += [f'Z_b Mom. BLD_1 pos {bld_station[0]:.3f} [Nm]']
                channels_out += [f'X_b Trl.Def. BLD_1 pos {bld_station[0]:.3f} [m]']
                channels_out += [f'Y_b Trl.Def. BLD_1 pos {bld_station[0]:.3f} [m]']
                channels_out += [f'Z_b Trl.Def. BLD_1 pos {bld_station[0]:.3f} [m]']
                channels_out += [f'X_b Rot.Def. BLD_1 pos {bld_station[0]:.3f} [deg]']
                channels_out += [f'Y_b Rot.Def. BLD_1 pos {bld_station[0]:.3f} [deg]']
                channels_out += [f'Z_b Rot.Def. BLD_1 pos {bld_station[0]:.3f} [deg]']
                channels_out += [f'X_c Aero. Force BLD_1 pos {bld_station[0]:.3f} [N/m]']
                channels_out += [f'Y_c Aero. Force BLD_1 pos {bld_station[0]:.3f} [N/m]']
                #channels_out += [f'Axial Induction BLD_1 pos {bld_station[0]:.3f} [-]']
                #channels_out += [f'Lift Coefficient BLD_1 pos {bld_station[0]:.3f} [-]']
                #channels_out += [f'Drag Coefficient BLD_1 pos {bld_station[0]:.3f} [-]']
                channels_out += [f'Z_l For. BLD_2 pos {bld_station[1]:.3f} [N]']
                channels_out += [f'X_l Mom. BLD_2 pos {bld_station[1]:.3f} [Nm]']
                channels_out += [f'Y_l Mom. BLD_2 pos {bld_station[1]:.3f} [Nm]']
                channels_out += [f'Angle of Attack BLD_2 pos {bld_station[1]:.3f} [deg]']

                
                if self.n_blades == 3:
                    channels_out += [f'Z_l For. BLD_3 pos {bld_station[2]:.3f} [N]']
                    channels_out += [f'X_l Mom. BLD_3 pos {bld_station[2]:.3f} [Nm]']
                    channels_out += [f'Y_l Mom. BLD_3 pos {bld_station[2]:.3f} [Nm]']
                    channels_out += [f'Angle of Attack BLD_3 pos {bld_station[2]:.3f} [deg]']
            for twr_station in twr_stations:
                channels_out += [f'X_l For. TWR pos {twr_station:.3f} [N]']
                channels_out += [f'Y_l For. TWR pos {twr_station:.3f} [N]']
                channels_out += [f'Z_l For. TWR pos {twr_station:.3f} [N]']
                channels_out += [f'X_l Mom. TWR pos {twr_station:.3f} [Nm]']
                channels_out += [f'Y_l Mom. TWR pos {twr_station:.3f} [Nm]']
                channels_out += [f'Z_l Mom. TWR pos {twr_station:.3f} [Nm]']

            channels_out += ["X_c Tip Trl.Def. (OOP) BLD_1 [m]", "Y_c Tip Trl.Def. (IP) BLD_1 [m]", "Z_c Tip Trl.Def. BLD_1 [m]", "X_c Tip Trl.Def. (OOP) BLD_2 [m]", "Y_c Tip Trl.Def. (IP) BLD_2 [m]", "Z_c Tip Trl.Def. BLD_2 [m]"]
            channels_out += ["X_c RootBend. Mom. (IP) BLD_1 [Nm]", "Y_c RootBend. Mom. (OOP) BLD_1 [Nm]", "Z_c RootBend. Mom. BLD_1 [Nm]", "X_c RootBend. Mom. (IP) BLD_2 [Nm]", "Y_c RootBend. Mom. (OOP) BLD_2 [Nm]", "Z_c RootBend. Mom. BLD_2 [Nm]"]
            channels_out += ["X_b Tip Trl.Def. (FLAP) BLD_1 [m]", "Y_b Tip Trl.Def. (EDGE) BLD_1 [m]", "Z_b Tip Trl.Def. (LONG) BLD_1 [m]", "X_b Tip Trl.Def. (FLAP) BLD_2 [m]", "Y_b Tip Trl.Def. (EDGE) BLD_2 [m]", "Z_b Tip Trl.Def. (LONG) BLD_2 [m]"]
            channels_out += ["X_b RootBend. Mom. BLD_1 [Nm]", "Y_b RootBend. Mom. BLD_1 [Nm]", "Z_b RootBend. Mom. BLD_1 [Nm]", "X_b RootBend. Mom. BLD_2 [Nm]", "Y_b RootBend. Mom. BLD_2 [Nm]", "Z_b RootBend. Mom. BLD_2 [Nm]"]
            channels_out += ["X_c Root For. BLD_1 [N]","Y_c Root For. BLD_1 [N]","Z_c Root For. BLD_1 [N]", "X_c Root For. BLD_2 [N]","Y_c Root For. BLD_2 [N]","Z_c Root For. BLD_2 [N]"]
            channels_out += ["X_b Root For. BLD_1 [N]",  "Y_b Root For. BLD_1 [N]", "Z_b Root For. BLD_1 [N]", "X_b Root For. BLD_2 [N]",  "Y_b Root For. BLD_2 [N]", "Z_b Root For. BLD_2 [N]"]
            channels_out += ["Aero. Power Coefficient [-]", "Thrust Coefficient [-]"]
            channels_out += ["Rotational Speed [rpm]", "HSS Rpm [rpm]", "Yaw Angle [deg]", "LSS Azimuthal Pos. [deg]"]
            channels_out += ["Gen. Elec. Power [W]", "Gen. HSS Torque [Nm]", "Pitch Angle BLD_1 [deg]", "Pitch Angle BLD_2 [deg]"]
            channels_out += ["Abs Inflow Vel. at Hub [m/s]", "X_g Inflow Vel. at Hub [m/s]", "Y_g Inflow Vel. at Hub [m/s]", "Z_g Inflow Vel. at Hub [m/s]"]
            channels_out += ["X_g Inflow Vel. Rotor Avg. [m/s]", "Y_g Inflow Vel. Rotor Avg. [m/s]", "Z_g Inflow Vel. Rotor Avg. [m/s]"]
            channels_out += ["X_tb For. TWR Bot. Constr. [N]", "Y_tb For. TWR Bot. Constr. [N]", "Z_tb For. TWR Bot. Constr. [N]", "X_tb Mom. TWR Bot. Constr. [Nm]", "Y_tb Mom. TWR Bot. Constr. [Nm]", "Z_tb Mom. TWR Bot. Constr. [Nm]"]
            channels_out += ["X_tt For. TWR Top Constr. [N]", "Y_tt For. TWR Top Constr. [N]", "Z_tt For. TWR Top Constr. [N]", "X_tt Mom. TWR Top Constr. [Nm]", "Y_tt Mom. TWR Top Constr. [Nm]", "Z_tt Mom. TWR Top Constr. [Nm]"]
            channels_out += ["X_h For. Hub Const. [N]", "Y_h For. Hub Const. [N]", "Z_h For. Hub Const. [N]"] # equivalent to "LSShftFxa", "LSShftFya", "LSShftFza"] rotating 
            channels_out += ["X_s For. Shaft Const. [N]", "Y_s For. Shaft Const. [N]", "Z_s For. Shaft Const. [N]"]  # ["LSShftFxs", "LSShftFys", "LSShftFzs" non-rotating
            channels_out += ["Aero. LSS Torque [Nm]", "X_s Mom. Shaft Const. [Nm]", "Y_s Mom. Shaft Const. [Nm]", "Z_s Mom. Shaft Const. [Nm]", "Y_h Mom. Hub Const. [Nm]", "Z_h Mom. Hub Const. [Nm]"]
            channels_out += ["X_n Nac. Acc. [m^2/s]", "Y_n Nac. Acc. [m^2/s]", "Z_n Nac. Acc. [m^2/s]"]
            channels_out += ["Aero. Power [W]", "Wave Elevation at Global Pos. [m]", "HYDRO WavekinEval. Wave Elevation [m]"]
            channels_out += ["Pitch Vel. BLD_1 [deg/s]", "Pitch Vel. BLD_2 [deg/s]"]

            if self.n_blades == 3:
                channels_out += ["X_c Tip Trl.Def. (OOP) BLD_3 [m]", "Y_c Tip Trl.Def. (IP) BLD_3 [m]", "Z_c Tip Trl.Def. BLD_3 [m]"]
                channels_out += ["X_c RootBend. Mom. (IP) BLD_3 [Nm]", "Y_c RootBend. Mom. (OOP) BLD_3 [Nm]", "Z_c RootBend. Mom. BLD_3 [Nm]"]
                channels_out += ["X_b Tip Trl.Def. (FLAP) BLD_3 [m]", "Y_b Tip Trl.Def. (EDGE) BLD_3 [m]", "Z_b Tip Trl.Def. (LONG) BLD_3 [m]"]
                channels_out += ["X_b RootBend. Mom. BLD_3 [Nm]", "Y_b RootBend. Mom. BLD_3 [Nm]", "Z_b RootBend. Mom. BLD_3 [Nm]"]
                channels_out += ["X_c Root For. BLD_3 [N]","Y_c Root For. BLD_3 [N]","Z_c Root For. BLD_3 [N]"]
                channels_out += ["X_b Root For. BLD_3 [N]",  "Y_b Root For. BLD_3 [N]", "Z_b Root For. BLD_3 [N]"]
                channels_out += ["Pitch Angle BLD_3 [deg]"]
                channels_out += ["Pitch Vel. BLD_3 [deg/s]"]
            
            if modopt['flags']['floating']:
                channels_out += ["NP Trans. X_g [m]", "NP Trans. Y_g [m]", "NP Trans. Z_g [m]", "NP Roll X_l [deg]", "NP Pitch Y_l [deg]", "NP Yaw Z_l [deg]"]
                channels_out += [f'X_l Mean Tension MOO line{i+1} [N]' for i in range(self.n_mooring_lines)]
                channels_out += [f'Abs. For. MOO line{i+1} - Floater [N]' for i in range(self.n_mooring_lines)]
                
                # Axial mooring forces required for fatigue analysis
                if self.mooring_fatigue_active:
                    channels_out += [
                        f'X_l For. MOO line{i + 1} pos {station:.3f} [N]'
                        for i, stations in enumerate(self.qblade_fatigue_stations_by_line)
                        for station in stations
                    ]


            # Sensors required for monopile post-processing
            if modopt['flags']['monopile']:
                for idx, member in enumerate (self.qb_vt['QBladeOcean']['SUB_Sensors']):
                    if idx == len(self.qb_vt['QBladeOcean']['SUB_Sensors']) -1:
                        rel_member_pos = 1
                    else:
                        rel_member_pos = 0
                    channels_out += [f"X_l For. SUB_member_{member-1} pos {rel_member_pos:.3f} [N]"]
                    channels_out += [f"Y_l For. SUB_member_{member-1} pos {rel_member_pos:.3f} [N]"]
                    channels_out += [f"Z_l For. SUB_member_{member-1} pos {rel_member_pos:.3f} [N]"]
                    channels_out += [f"X_l Mom. SUB_member_{member-1} pos {rel_member_pos:.3f} [Nm]"]
                    channels_out += [f"Y_l Mom. SUB_member_{member-1} pos {rel_member_pos:.3f} [Nm]"]
                    channels_out += [f"Z_l Mom. SUB_member_{member-1} pos {rel_member_pos:.3f} [Nm]"]

            # Add user defined channels from modeling_options
            if self.qb_vt['QSim']['ADDCHANNELS']:
                channels_out += self.qb_vt['QSim']['ADDCHANNELS']
        else:
            logger.warning("NOSTRUCTURE is set to True, Only channels and hence DVs, constraints and merit figures that don't depend on CHRONO are available")
            channels_out = ["Time [s]"]
            channels_out += ["Power Coefficient [-]", "Thrust Coefficient [-]"]
            channels_out += ["Rotational Speed [rpm]", "Yaw Angle [deg]"]
            channels_out += ["Pitch Angle BLD_1 [deg]", "Pitch Angle BLD_2 [deg]"]
            channels_out += ["X_g Inflow Vel. at Hub [m/s]", "Y_g Inflow Vel. at Hub [m/s]", "Z_g Inflow Vel. at Hub [m/s]"]
            channels_out += ["Aerodynamic Power [W]"]

            if self.n_blades == 3:
                    channels_out += ["Pitch Angle BLD_3 [deg]"]
        
        return channels_out

    def get_ac_axis(self, inputs):
    
        # Get the absolute offset between pitch axis (rotation center) and aerodynamic center
        ch_offset = inputs['chord'] * (inputs['ac'] - inputs['le_location'])
        # Rotate it by the twist using the AD15 coordinate system
        x , y = util.rotate(0., 0., 0., ch_offset, -np.deg2rad(inputs['theta']))
        # Apply offset to determine the AC axis
        BlCrvAC = inputs['ref_axis_blade'][:,0] + x
        BlSwpAC = inputs['ref_axis_blade'][:,1] + y
    
        return BlCrvAC, BlSwpAC

    def write_QBLADE(self, qb_vt, inputs, discrete_inputs):
        modopt = self.options['modeling_options']
        writer = InputWriter_QBlade()
        
        # For each wind speed we want to generate a QBlade simulation - so we iterate through them
        i_qb_vt = copy.deepcopy(qb_vt) # create one instance of qb_vt per case to be simulated
        
        if qb_vt['QSim']['WNDTYPE'] == 1:
            cases = len(qb_vt['QTurbSim']['URef'])
            module = 'QTurbSim'
            wind_ref = 'URef'
            i_qb_vt['QSim']['MEANINF'] = 0 # has to be set as a number and not an array in order to avoid QBlade crashing
        else:
            cases = len(qb_vt['QSim']['MEANINF'])
            module = 'QSim'
            wind_ref = 'MEANINF'

        case_names = [self.QBLADE_namingOut + f'_{idx}' for idx in range(cases)]
        self._register_qblade_cases(case_names)
        
        for idx in range(cases):
            i_qb_vt[module][wind_ref]          = float(qb_vt[module][wind_ref][idx])
            i_qb_vt['QSim']['RPMPRESCRIBED']   = float(qb_vt['QSim']['RPMPRESCRIBED'][idx])
            i_qb_vt['QSim']['INITIAL_PITCH']   = float(qb_vt['QSim']['INITIAL_PITCH'][idx])
            i_qb_vt['QSim']['INITIAL_YAW']     = float(qb_vt['QSim']['INITIAL_YAW'][idx])
            i_qb_vt['QSim']['INITIAL_AZIMUTH'] = float(qb_vt['QSim']['INITIAL_AZIMUTH'][idx])

            if qb_vt['QBladeOcean']['override_wave']:
                i_qb_vt['QBladeOcean']['SIGHEIGHT']    = float(qb_vt['QBladeOcean']['SIGHEIGHT'][idx])
                i_qb_vt['QBladeOcean']['PEAKPERIOD']   = float(qb_vt['QBladeOcean']['PEAKPERIOD'][idx])
                i_qb_vt['QBladeOcean']['DIRMEAN']   = float(qb_vt['QBladeOcean']['DIRMEAN'][idx])
            
            if qb_vt['QSim']['WNDTYPE'] == 1:
                i_qb_vt['QTurbSim']['RandSeed1'] = int(qb_vt['QTurbSim']['RandSeed1'][idx])


            # add apendix based on wind speed to the file name
            QBLADE_namingOut_appendix = f'_{idx}'
            writer.qb_vt = i_qb_vt
            writer.QBLADE_runDirectory  = self.QBLADE_runDirectory
            writer.QBLADE_namingOut     = case_names[idx]

            if idx == (cases-1) and modopt['General']['qblade_configuration']['store_turbines']:
                self.qb_vt_stored = i_qb_vt
                self.QBLADE_namingOut_stored = case_names[idx]

            writer.execute()

    def write_QBLADE_DLCGenerator(self, qb_vt, inputs, discrete_inputs,case_list,case_name):
        modopt = self.options['modeling_options']
        writer = InputWriter_QBlade()
        
        # For each case we want to generate a QBlade simulation - so we iterate through them
        i_qb_vt = copy.deepcopy(qb_vt) # create one instance of qb_vt per case to be simulated

        cases = len(case_name)
        
        for idx in range(cases):

            # hardcode for now
            i_qb_vt['QSim']['wave_flag']      = True
            # i_qb_vt['QBladeOcean']['WAVETYPE'] = 3
            i_qb_vt['QSim']['INITIAL_AZIMUTH'] = 0
                
            i_qb_vt['QTurbSim']['URef']         = case_list[idx][('QSim', 'MEANINF')]
            i_qb_vt['QSim']['MEANINF']          = 0
            i_qb_vt['QSim']['WNDTYPE']          = case_list[idx][('QSim', 'WNDTYPE')]
            i_qb_vt['QTurbSim']['TurbSimInp']   = case_list[idx][('QTurbSim', 'TurbSimInp')]
            i_qb_vt['QSim']['HORANGLE']         = case_list[idx][('QSim', 'HORANGLE')]
            i_qb_vt['QSim']['TMax']             = case_list[idx][('QSim', 'TMax')]
            i_qb_vt['QSim']['NUMTIMESTEPS']     = int(i_qb_vt['QSim']['TMax'] / i_qb_vt['QSim']['TIMESTEP'])
            i_qb_vt['QSim']['STOREFROM']        = case_list[idx][('QSim', 'STOREFROM')]
            
            i_qb_vt['QSim']['RPMPRESCRIBED']   = case_list[idx][('QSim', 'RPMPRESCRIBED')]
            i_qb_vt['QSim']['INITIAL_PITCH']   = case_list[idx][('QSim', 'INITIAL_PITCH')]
            i_qb_vt['QSim']['INITIAL_YAW']     = case_list[idx][('QSim', 'INITIAL_YAW')]
            # i_qb_vt['QSim']['INITIAL_AZIMUTH'] = 0

            i_qb_vt['QBladeOcean']['SIGHEIGHT']    = case_list[idx][('QBladeOcean', 'SIGHEIGHT')]
            i_qb_vt['QBladeOcean']['PEAKPERIOD']   = case_list[idx][('QBladeOcean', 'PEAKPERIOD')]
            i_qb_vt['QBladeOcean']['DIRMEAN']      = case_list[idx][('QBladeOcean', 'DIRMEAN')]
            for (module, key), value in case_list[idx].items():
                if module in ['QSim', 'QBladeOcean'] and key not in ['MEANINF', 'TMax']: i_qb_vt[module][key] = value
            if ('QBladeOcean', 'AUTOGAMMA') in case_list[idx] and not i_qb_vt['QBladeOcean']['AUTOGAMMA'] and i_qb_vt['QBladeOcean']['WAVETYPE'] != 3: raise ValueError('Custom manual gamma requires the shared JONSWAP/PM spectrum; set wave_spectrum explicitly')
            seed = case_list[idx][('QBladeOcean', 'RANDSEED')]
            i_qb_vt['QBladeOcean']['RANDSEED'] = seed if ('QBladeOcean', 'AUTOGAMMA') in case_list[idx] and 0 <= seed <= 65535 else seed % 65535
            if seed != i_qb_vt['QBladeOcean']['RANDSEED']: logger.warning('QBlade case %s wave seed %s maps to %s in its supported [0, 65535] range.', case_name[idx], seed, i_qb_vt['QBladeOcean']['RANDSEED'])

            # add apendix based on wind speed to the file name
            writer.qb_vt = i_qb_vt
            writer.QBLADE_runDirectory  = self.QBLADE_runDirectory
            writer.QBLADE_namingOut     = case_name[idx] # +'_U'+str(case_list[idx][('QSim', 'MEANINF')])+'_WindSeed'+str(case_list[idx][('QBladeOcean', 'RANDSEED')])+'_WaveSeed'+str(case_list[idx][('QBladeOcean', 'RANDSEED')])

            if idx == (cases-1) and modopt['General']['qblade_configuration']['store_turbines']:
                self.qb_vt_stored = i_qb_vt
                self.QBLADE_namingOut_stored =  case_name[idx]

            writer.execute()

    def init_QBlade_model(self):
        modopt = self.options['modeling_options']
        qb_vt = modopt['General']['qblade_configuration']['qb_vt']

        qb_vt['QSim']             = {}
        qb_vt['Main']             = {}
        qb_vt['Tower']            = {}
        qb_vt['Blade']            = {}
        qb_vt['Aero']             = {}
        qb_vt['Turbine']          = {}
        qb_vt['QBladeOcean']      = {}
        qb_vt['QTurbSim']         = {}
        qb_vt['Blade_6x6']        = {}

        qb_vt = self.load_QBlade_model_opts(qb_vt)
        return qb_vt

    def load_QBlade_model_opts(self,qb_vt,modeling_options={}):
        # Can provide own modeling options, used when we don't want to use default OpenFAST options
        if not modeling_options:
            modeling_options = self.options['modeling_options']

        if 'simulation' in modeling_options['QBlade']:
            for key in modeling_options['QBlade']['simulation']:
                qb_vt['QSim'][key] = modeling_options['QBlade']['simulation'][key]
        if 'Main' in modeling_options['QBlade']:
            for key in modeling_options['QBlade']['Main']:
                qb_vt['Main'][key] = modeling_options['QBlade']['Main'][key]
        if 'Tower' in modeling_options['QBlade']:
            for key in modeling_options['QBlade']['Tower']:
                qb_vt['Tower'][key] = modeling_options['QBlade']['Tower'][key]
        if 'Blade' in modeling_options['QBlade']:
            for key in modeling_options['QBlade']['Blade']:
                qb_vt['Blade'][key] = modeling_options['QBlade']['Blade'][key]
        if 'Aero' in modeling_options['QBlade']:
            for key in modeling_options['QBlade']['Aero']:
                qb_vt['Aero'][key] = modeling_options['QBlade']['Aero'][key]
        if 'Turbine' in modeling_options['QBlade']:
            for key in modeling_options['QBlade']['Turbine']:
                qb_vt['Turbine'][key] = modeling_options['QBlade']['Turbine'][key]
        if 'QBladeOcean' in modeling_options['QBlade']:
            for key in modeling_options['QBlade']['QBladeOcean']:
                qb_vt['QBladeOcean'][key] = modeling_options['QBlade']['QBladeOcean'][key]
        if 'QTurbSim' in modeling_options['QBlade']:
            for key in modeling_options['QBlade']['QTurbSim']:
                qb_vt['QTurbSim'][key] = modeling_options['QBlade']['QTurbSim'][key]
        return qb_vt

    def post_process(self, summary_stats, extreme_table, DELs, damage, chan_time, inputs, outputs, discrete_inputs, dlc_generator, discrete_outputs):
        # leaning heavily on equivalent funtion in "openmdao_openfast.py"
        # TODO do the post-processing acutally for DLCs and not only idealized cases
        modopt = self.options['modeling_options']
        
        failed_sim_ids = self.get_failed_sim_ids()
        if failed_sim_ids:
            outputs['qblade_failed'] = 2
        else:
            outputs['qblade_failed'] = 0

        uls_summary_stats, uls_extreme_table = self._prepare_uls_results(summary_stats, extreme_table, dlc_generator, failed_sim_ids)
        explicit_analysis = dlc_generator is not None and any(getattr(case, 'analysis_type', '') for case in dlc_generator.cases)
        load_stats, load_extremes = (uls_summary_stats, uls_extreme_table) if explicit_analysis else (summary_stats, extreme_table)
        uls_available = not explicit_analysis or len(uls_summary_stats) > 0
        uls_chan_time = chan_time
        if explicit_analysis and not self.qb_vt['Turbine']['NOSTRUCTURE'] and chan_time:
            time_rows = self._timeseries_case_row_map(chan_time, dlc_generator.n_cases, failed_sim_ids)
            uls_chan_time = [chan_time[time_rows[i]] for i in self._uls_case_ids if i in time_rows]
        mooring_uls_summary_stats = None
        if modopt['flags']['mooring']:
            mooring_uls_summary_stats, _ = self._prepare_uls_results(
                summary_stats, extreme_table, dlc_generator, failed_sim_ids, mooring=True
            )
        
        if not self.qb_vt['Turbine']['NOSTRUCTURE']:
            if uls_available and self.options['modeling_options']['flags']['blade']:
                outputs = self.get_blade_loading(load_stats, load_extremes, inputs, outputs)
                outputs = self.get_rotor_loading(load_stats, outputs)
            if uls_available and self.options['modeling_options']['flags']['tower']:
                outputs = self.get_tower_loading(uls_summary_stats, uls_extreme_table, inputs, outputs)
            if uls_available and modopt['flags']['monopile']:
                try:
                    outputs = self.get_monopile_loading(load_stats, load_extremes, inputs, outputs)
                except Exception as e:
                    logger.error(f"[MONOPILE LOADING] Error in get_monopile_loading: {e}", exc_info=True)
                    return outputs

            if modopt['flags']['mooring']:
                try:
                    if not explicit_analysis or len(mooring_uls_summary_stats): outputs = self.get_mooring_loading(mooring_uls_summary_stats, inputs, outputs, modopt)

                    if self.mooring_fatigue_active:
                        outputs = self.get_mooring_fatigue_load_sum(
                            summary_stats, chan_time, outputs, dlc_generator,
                            failed_sim_ids, discrete_inputs['turbine_class'],
                        )

                    outputs = self._update_mooring_constraints(inputs, outputs, discrete_outputs)

                except Exception as e:
                    logger.error(f"[MOORING LOADING] Error in mooring post-processing: {e}", exc_info=True)
                    raise


            # AEP calculation is not very robust when various simulations in an iteration fail. to avoid crashing a full optimization, we wrap it in a try/except block
            try:
                outputs = self.calculate_AEP(summary_stats, inputs, outputs, discrete_inputs, dlc_generator, failed_sim_ids)
            except IndexError as ie:
                logger.warning(f"[AEP] IndexError in calculate_AEP: {ie}. Skipping AEP calculation this iteration.")
            except Exception as e:
                logger.error(f"[AEP] Unexpected error in calculate_AEP: {e}", exc_info=True)

            outputs = self.get_weighted_DELs(DELs, damage, discrete_inputs, outputs, dlc_generator, failed_sim_ids)
            
            if uls_available: outputs = self.get_control_measures(load_stats, chan_time, inputs, outputs)

            if uls_available and modopt['flags']['floating']: # TODO: or (modopt['QBlade']['from_qblade'] and self.qb_vt['Fst']['CompMooring']>0):
                outputs = self.get_floating_measures(load_stats, uls_chan_time, inputs, outputs)
            
            # Save Data
            if modopt['General']['qblade_configuration']['save_timeseries']:
                self.save_timeseries(chan_time, dlc_generator, failed_sim_ids)

            if modopt['General']['qblade_configuration']['save_iterations']:
                self.save_iterations(summary_stats,DELs,discrete_outputs)

            if modopt['General']['qblade_configuration']['store_turbines']:
                self.store_turbines()

            # Populate tower fatigue discrete metadata.
            # Guarded by TowerFatigue.flag AND save_timeseries — the .p files must
            # already exist before this block records their paths.
            if (modopt.get("TowerFatigue", {}).get("flag", False)
                    and modopt['General']['qblade_configuration']['save_timeseries']):

                ts_dir = os.path.join(
                    self.QBLADE_runDirectory,
                    'iteration_' + str(self.qb_inumber),
                    'timeseries',
                )

                if dlc_generator is None:
                    raise ValueError("TowerFatigue requires DLCGenerator Custom cases.")
                self._select_dlc_cases(dlc_generator)

                _fatigue_ids = [
                    case_id for case_id in self._fatigue_case_ids
                    if float(dlc_generator.cases[case_id].probability) > 0.0
                ]
                if not _fatigue_ids:
                    raise ValueError("TowerFatigue requires at least one Custom DLC with positive probability.")

                _failed_set = set(int(case_id) for case_id in (failed_sim_ids or []))
                _available = self._timeseries_case_row_map(chan_time, dlc_generator.n_cases, failed_sim_ids)
                _fatigue_ids = [case_id for case_id in _fatigue_ids if case_id in _available and case_id not in _failed_set]

                _qblade_case_names = tuple(self._qblade_case_name_to_id)
                _case_names = [_qblade_case_names[case_id] for case_id in _fatigue_ids]
                _case_prob = [float(dlc_generator.cases[case_id].probability) for case_id in _fatigue_ids]
                _case_files = [name + '.parquet' for name in _case_names]

                _missing_files = [file_name for file_name in _case_files if not os.path.isfile(os.path.join(ts_dir, file_name))]
                if _missing_files:
                    raise RuntimeError(f"Tower fatigue time-series files are missing: {_missing_files}")

                if not (len(_case_names) == len(_case_prob) == len(_case_files)):
                    raise RuntimeError(
                        "Tower fatigue metadata length mismatch: "
                        f"names={len(_case_names)}, prob={len(_case_prob)}, "
                        f"files={len(_case_files)}."
                    )
                if any(not np.isfinite(_p) or _p < 0.0 for _p in _case_prob):
                    raise ValueError(
                        "Tower fatigue case probabilities must be finite and non-negative."
                    )
                if _case_prob and np.sum(_case_prob) <= 0.0:
                    raise ValueError(
                        "TowerFatigue is active, but the sum of tower fatigue case probabilities "
                        "is zero. At least one Custom QBlade case must have a positive "
                        "probability; otherwise fatigue_damage and constr_fatigue would be "
                        "incorrectly returned as zero."
                    )

                discrete_outputs['tower_fatigue_ts_dir']          = ts_dir
                discrete_outputs['tower_fatigue_case_names']      = tuple(_case_names)
                discrete_outputs['tower_fatigue_case_probability'] = tuple(_case_prob)
                discrete_outputs['tower_fatigue_case_files']      = tuple(_case_files)
                discrete_outputs['tower_fatigue_load_channels']   = tuple(
                    self._build_qblade_tower_fatigue_load_channels()
                )

            # Fixed-load outer-loop: capture outputs so they can be returned frozen on
            # subsequent optimizer evaluations.  This runs unconditionally when
            # freeze_loads is True so that the snapshot is always current.
            if modopt['QBlade']['freeze_loads']:
                self._frozen_outputs = {name: np.copy(outputs[name]) for name in outputs}
                if modopt.get("TowerFatigue", {}).get("flag", False):
                    _tf_keys = (
                        "tower_fatigue_ts_dir",
                        "tower_fatigue_case_names",
                        "tower_fatigue_case_probability",
                        "tower_fatigue_case_files",
                        "tower_fatigue_load_channels",
                    )
                    self._frozen_tower_fatigue_metadata = {
                        k: copy.deepcopy(discrete_outputs[k]) for k in _tf_keys
                    }
                freeze_save_dir = os.path.join(self.QBLADE_runDirectory,
                                               'iteration_' + str(self.qb_inumber))
                os.makedirs(freeze_save_dir, exist_ok=True)
                frozen_loads_path = os.path.join(freeze_save_dir, 'frozen_loads.p')
                with open(frozen_loads_path, 'wb') as _f:
                    pickle.dump(self._frozen_outputs, _f)
                print(f"[QBLADELoadCases] Frozen loads saved to {frozen_loads_path}")
        else:
            outputs = self.calculate_AEP(summary_stats, inputs, outputs, discrete_inputs, dlc_generator, failed_sim_ids)

    def _result_case_row_map(self, result_table, n_cases, failed_sim_ids, table_name):
        """Map global QBlade case IDs to row positions in a pCrunch result table."""
        if result_table is None:
            raise RuntimeError(f"{table_name} is None")

        if not self._qblade_case_name_to_id:
            raise RuntimeError(f"{table_name} cannot be mapped without registered QBlade case names.")

        # Table rows may be reordered independently of the wrapper time series.
        # A matching row count or RangeIndex does not establish case identity.
        # Unknown labels must fail, never fall back to a positional association.
        result_case_ids = [self._qblade_case_id(label) for label in result_table.index]

        if len(set(result_case_ids)) != len(result_case_ids):
            raise RuntimeError(f"{table_name} contains duplicated QBlade case IDs: {result_case_ids}")
        invalid = [case_id for case_id in result_case_ids if case_id < 0 or case_id >= n_cases]
        if invalid:
            raise RuntimeError(f"{table_name} contains case IDs outside [0, {n_cases - 1}]: {invalid}")

        failed_set = set(int(case_id) for case_id in (failed_sim_ids or []))
        returned_failed = sorted(failed_set.intersection(result_case_ids))
        if returned_failed:
            raise RuntimeError(f"{table_name} contains results for cases marked failed: {returned_failed}.")

        return {
            case_id: row_position
            for row_position, case_id in enumerate(result_case_ids)
        }

    def get_weighted_DELs(self, DELs, damage, discrete_inputs, outputs, dlc_generator, failed_sim_ids):
        modopt = self.options['modeling_options']

        custom_ids = [i for i, case in enumerate(dlc_generator.cases) if case.label == 'Custom' and getattr(case, 'analysis_type', '') != 'U'] if dlc_generator is not None else []

        if dlc_generator is None:
            if not DELs.index.equals(damage.index):
                raise RuntimeError("DEL and damage tables do not have the same QBlade case index.")
            legacy_U = self.qb_vt['QTurbSim']['URef'] if self.qb_vt['QSim']['WNDTYPE'] == 1 else self.qb_vt['QSim']['MEANINF']
            case_to_row = self._result_case_row_map(DELs, len(legacy_U), failed_sim_ids, "DEL table")
            legacy_U = np.asarray([legacy_U[case_id] for case_id in case_to_row], dtype=float)

        # ============================================================
        # CASE 1: Custom DLCs are present
        #
        # Use the explicit case-level probabilities associated with the
        # Custom lifetime population. Do not reconstruct them from URef
        # and do not renormalize them.
        # ============================================================
        if custom_ids or dlc_generator is not None and all(case.label == 'Custom' for case in dlc_generator.cases):
            case_prob_all = np.asarray([dlc_generator.cases[i].probability for i in custom_ids], dtype=float)

            if not np.all(np.isfinite(case_prob_all)) or np.any(case_prob_all < 0.0):
                raise RuntimeError("Custom DLC case probabilities must be finite and non-negative.")

            prob_sum = np.sum(case_prob_all)

            if custom_ids and prob_sum <= 0.0:
                raise RuntimeError("Custom DLC case probabilities must have a positive sum before fatigue weighting.")

            if abs(prob_sum - 1.0) > 1.e-3:
                logger.warning(f"WARNING: Custom DLC case probabilities sum to {prob_sum:.6f}, not 1.0. Fatigue DEL/damage weighting will use the provided probability mass without normalization.")

            failed_sim_ids = failed_sim_ids or []

            if len(DELs) != len(damage):
                raise RuntimeError(f"DEL/damage row mismatch: DELs={len(DELs)}, damage={len(damage)}")

            if not DELs.index.equals(damage.index):
                raise RuntimeError("DEL and damage tables do not have the same QBlade case index.")

            case_to_row = self._result_case_row_map(DELs, dlc_generator.n_cases, failed_sim_ids, "DEL table")

            missing_positive_custom = [case_id for case_id in custom_ids if float(dlc_generator.cases[case_id].probability) > 0.0 and case_id not in case_to_row]

            if missing_positive_custom:
                logger.warning(f"Skipping failed/missing positive-probability Custom cases: {missing_positive_custom}.")

            # Custom cases with probability == 0 do not contribute to
            # fatigue and therefore do not need to enter the aggregation.
            active_ids = [case_id for case_id in custom_ids if case_id in case_to_row and float(dlc_generator.cases[case_id].probability) > 0.0]

            active_rows = [case_to_row[case_id] for case_id in active_ids]

            DELs = DELs.iloc[active_rows].copy().reset_index(drop=True)
            damage = damage.iloc[active_rows].copy().reset_index(drop=True)

            # Preserve exactly the Custom joint-state probabilities.
            ws_prob = np.asarray([dlc_generator.cases[case_id].probability for case_id in active_ids], dtype=float)

        # ============================================================
        # CASE 2: DLCGenerator is active, but there are NO Custom DLCs
        #
        # Preserve the dev-tst benchmark policy:
        #
        # - if DLC 1.2 / 6.4 / 7.2 are present, use only those;
        # - otherwise use all generated DLC cases;
        # - use one URef for every actual generated case;
        # - calculate Weibull weights and normalize them.
        #
        # The only change with respect to the historical benchmark is
        # that pCrunch rows are selected using explicit case identity,
        # rather than assuming row number == global DLC case ID.
        # ============================================================
        elif dlc_generator is not None:
            failed_sim_ids = failed_sim_ids or []

            if len(DELs) != len(damage):
                raise RuntimeError(f"DEL/damage row mismatch: DELs={len(DELs)}, damage={len(damage)}")

            if not DELs.index.equals(damage.index):
                raise RuntimeError("DEL and damage tables do not have the same QBlade case index.")

            case_to_row = self._result_case_row_map(DELs, dlc_generator.n_cases, failed_sim_ids, "DEL table")

            # Same standard fatigue-DLC selection used by dev-tst.
            standard_fatigue_ids = [i for i, case in enumerate(dlc_generator.cases) if case.label in ['1.2', '6.4', '7.2']]

            if standard_fatigue_ids:
                selected_ids = standard_fatigue_ids
            else:
                selected_ids = [i for i, case in enumerate(dlc_generator.cases) if case.label != 'Custom']

            # Only successfully returned pCrunch cases can be included.
            active_ids = [case_id for case_id in selected_ids if case_id in case_to_row]

            if not active_ids:
                raise RuntimeError("No successful DLC cases are available for DEL/damage weighting.")

            active_rows = [case_to_row[case_id] for case_id in active_ids]

            DELs = DELs.iloc[active_rows].copy().reset_index(drop=True)
            damage = damage.iloc[active_rows].copy().reset_index(drop=True)

            # One URef for every actual generated DLC case.
            # Repeated seeds therefore give repeated URef entries,
            # reproducing the historical dev-tst behaviour.
            U = np.asarray([dlc_generator.cases[case_id].URef for case_id in active_ids], dtype=float)

            logger.warning("WARNING: No Custom DLC probabilities are available. Fatigue DEL/damage weighting is using Weibull wind-speed probabilities following the dev-tst policy.")

            pp = PowerProduction(discrete_inputs['turbine_class'])
            ws_prob = np.asarray(pp.prob_WindDist(U, disttype='pdf'), dtype=float)
            prob_sum = np.sum(ws_prob)

            if len(ws_prob) == 0 or not np.all(np.isfinite(ws_prob)) or prob_sum <= 0.0:
                raise RuntimeError("Invalid Weibull probabilities for DEL/damage weighting.")

            ws_prob /= prob_sum

        # ============================================================
        # CASE 3: no DLCGenerator, TurbSim wind
        #
        # Preserve the previous QBtoWEIS behaviour:
        # use QTurbSim.URef and remove failed simulations from U.
        # ============================================================
        elif self.qb_vt['QSim']['WNDTYPE'] == 1:
            U = legacy_U

            logger.warning("WARNING: Fatigue DEL/damage weighting is falling back to Weibull wind-speed probabilities because DLCGenerator is not active.")

            pp = PowerProduction(discrete_inputs['turbine_class'])
            ws_prob = np.asarray(pp.prob_WindDist(U, disttype='pdf'), dtype=float)
            prob_sum = np.sum(ws_prob)

            if len(ws_prob) == 0 or not np.all(np.isfinite(ws_prob)) or prob_sum <= 0.0:
                raise RuntimeError("Invalid Weibull probabilities for DEL/damage weighting.")

            ws_prob /= prob_sum

        # ============================================================
        # CASE 4: no DLCGenerator and non-TurbSim wind
        #
        # Preserve the previous QBtoWEIS behaviour:
        # use QSim.MEANINF.
        # ============================================================
        else:
            U = legacy_U

            logger.warning("WARNING: Fatigue DEL/damage weighting is falling back to Weibull wind-speed probabilities because DLCGenerator is not active.")

            pp = PowerProduction(discrete_inputs['turbine_class'])
            ws_prob = np.asarray(pp.prob_WindDist(U, disttype='pdf'), dtype=float)
            prob_sum = np.sum(ws_prob)

            if len(ws_prob) == 0 or not np.all(np.isfinite(ws_prob)) or prob_sum <= 0.0:
                raise RuntimeError("Invalid Weibull probabilities for DEL/damage weighting.")

            ws_prob /= prob_sum

        # ============================================================
        # COMMON WEIGHTING
        # ============================================================
        DELs = DELs.reset_index(drop=True)
        damage = damage.reset_index(drop=True)
        ws_prob = np.asarray(ws_prob, dtype=float)

        if len(DELs) != len(ws_prob) or len(damage) != len(ws_prob):
            raise RuntimeError(f"Fatigue weighting length mismatch after case filtering: DELs={len(DELs)}, damage={len(damage)}, probabilities={len(ws_prob)}")

        # Scale all DELs and damage by probability and collapse over
        # the various DLCs. Also work around NaNs.
        DELs = DELs.fillna(0.0).multiply(ws_prob, axis=0).sum()
        damage = damage.fillna(0.0).multiply(ws_prob, axis=0).sum()

        # Standard DELs for blade root and tower base
        outputs['DEL_RootMyb'] = np.max([DELs[f'Y_b RootBend. Mom. BLD_{k+1}'] for k in range(self.n_blades)])
        outputs['DEL_RootMxb'] = np.max([DELs[f'X_b RootBend. Mom. BLD_{k+1}'] for k in range(self.n_blades)])
        outputs['DEL_RootMzb'] = np.max([DELs[f'Z_b RootBend. Mom. BLD_{k+1}'] for k in range(self.n_blades)])
        outputs['DEL_TwrBsMyt'] = DELs['TwrBsM']
        outputs['DEL_XtbMom'] = DELs['XtbMom']
        outputs['DEL_YtbMom'] = DELs['YtbMom']
        outputs['DEL_ZtbMom'] = DELs['ZtbMom']
        outputs['DEL_TwrBsMyt_ratio'] = DELs['TwrBsM'] / self.options['opt_options']['constraints']['control']['DEL_TwrBsMyt']['max']

        # Compute total fatigue damage in spar caps at blade root and
        # trailing edge at maximum chord location.
        if not modopt['QBlade']['from_qblade']:
            for k in range(1, self.n_blades + 1):
                for u in ['U', 'L']:
                    damage[f'BladeRootSpar{u}_Axial{k}'] = damage[f'RootSpar{u}_Fzb{k}'] + damage[f'RootSpar{u}_Mxb{k}'] + damage[f'RootSpar{u}_Myb{k}']
                    damage[f'BladeMaxcTE{u}_Axial{k}'] = damage[f'Spn2te{u}_FLzb{k}'] + damage[f'Spn2te{u}_MLxb{k}'] + damage[f'Spn2te{u}_MLyb{k}']

            # Compute total fatigue damage in low speed shaft,
            # tower base and monopile base.
            damage['LSSAxial'] = 0.0
            damage['LSSShear'] = 0.0
            damage['TowerBaseAxial'] = 0.0
            damage['TowerBaseShear'] = 0.0
            damage['MonopileBaseAxial'] = 0.0
            damage['MonopileBaseShear'] = 0.0

            for s in ['Ax', 'Sh']:
                sstr = 'Axial' if s == 'Ax' else 'Shear'
                for ik, k in enumerate(['F', 'M']):
                    for ix, x in enumerate(['x', 'yz']):
                        damage[f'LSS{sstr}'] += damage[f'LSShft{s}{k}{x}a']

            for s in ['Ax', 'Sh']:
                sstr = 'Axial' if s == 'Ax' else 'Shear'
                for ik, k in enumerate(['For', 'Mom']):
                    for ix, x in enumerate(['Z', 'XY']):
                        damage[f'TowerBase{sstr}'] += damage[f'TwrBs{s}{k}{x}t']
                        if modopt['flags']['monopile'] and modopt['QBlade']['flag']:
                            damage[f'MonopileBase{sstr}'] += damage[f'M1N1{s}{k}K{x}e']

            # Assemble damages
            outputs['damage_blade_root_sparU'] = np.max([damage[f'BladeRootSparU_Axial{k+1}'] for k in range(self.n_blades)])
            outputs['damage_blade_root_sparL'] = np.max([damage[f'BladeRootSparL_Axial{k+1}'] for k in range(self.n_blades)])
            outputs['damage_blade_maxc_teU'] = np.max([damage[f'BladeMaxcTEU_Axial{k+1}'] for k in range(self.n_blades)])
            outputs['damage_blade_maxc_teL'] = np.max([damage[f'BladeMaxcTEL_Axial{k+1}'] for k in range(self.n_blades)])
            outputs['damage_lss'] = np.sqrt(damage['LSSAxial']**2 + damage['LSSShear']**2)
            outputs['damage_tower_base'] = np.sqrt(damage['TowerBaseAxial']**2 + damage['TowerBaseShear']**2)
            outputs['damage_monopile_base'] = np.sqrt(damage['MonopileBaseAxial']**2 + damage['MonopileBaseShear']**2)

            # Log damages
            if self.options['opt_options']['constraints']['damage']['tower_base']['log']:
                outputs['damage_tower_base'] = np.log(outputs['damage_tower_base'])

        return outputs
    
    def calculate_AEP(self, sum_stats, inputs, outputs, discrete_inputs, dlc_generator, failed_sim_ids):

        modopts = self.options['modeling_options']
        DLCs = [i_dlc['DLC'] for i_dlc in modopts['DLC_driver']['DLCs']]
        DLC_label_for_AEP = get_dlc_label_for_aep(DLCs)
        if DLC_label_for_AEP is None:
            DLC_label_for_AEP = '1.1'
            logger.warning('WARNING: No dedicated AEP-like DLC was found. Falling back to DLC 1.1 logic if matching cases exist.')
        elif DLC_label_for_AEP != 'AEP':
            logger.warning(f'WARNING: DLC {DLC_label_for_AEP} is being used for AEP calculations. Use the AEP DLC for more accurate wind modeling with constant TI.')

        if self.qb_vt['QSim']['DLCGenerator']:
            idx_pwrcrv = []
            U = []
            for i_case in range(dlc_generator.n_cases):
                if dlc_generator.cases[i_case].label == DLC_label_for_AEP:
                    idx_pwrcrv.append(i_case)
                    U.append(dlc_generator.cases[i_case].URef)

            if len(idx_pwrcrv) == 0 and DLC_label_for_AEP != 'Custom':
                custom_ids = [i_case for i_case in range(dlc_generator.n_cases) if dlc_generator.cases[i_case].label == 'Custom']
                if len(custom_ids) > 0:
                    logger.warning('WARNING: No cases matched the selected AEP-like DLC label. Falling back to Custom DLC cases for AEP calculation.')
                    DLC_label_for_AEP = 'Custom'
                    idx_pwrcrv = custom_ids
                    U = [dlc_generator.cases[i_case].URef for i_case in custom_ids]

            requested_case_ids = list(idx_pwrcrv)
            case_to_row = self._result_case_row_map(
                sum_stats,
                dlc_generator.n_cases,
                failed_sim_ids,
                "summary statistics table",
            )

            # Keep original case IDs for probability lookup, but select compressed rows.
            idx_pwrcrv = np.array(
                [case_id for case_id in requested_case_ids if case_id in case_to_row],
                dtype=int,
            )
            if len(idx_pwrcrv) == 0:
                raise RuntimeError("No successful QBlade cases are available for AEP calculation")

            row_pwrcrv = [case_to_row[case_id] for case_id in idx_pwrcrv]
            U = np.array(
                [dlc_generator.cases[case_id].URef for case_id in idx_pwrcrv],
                dtype=float,
            )
            stats_pwrcrv = sum_stats.iloc[row_pwrcrv].copy().reset_index(drop=True)
        
        else:
            U = []
            stats_pwrcrv = sum_stats.copy()   

        if not self.qb_vt['Turbine']['NOSTRUCTURE']:
            pwr_curve_vars_qb   = ['Gen. Elec. Power', 'Aero. Power Coefficient', 'Thrust Coefficient', 'Rotational Speed', 'Pitch Angle BLD_1']
        else:
            pwr_curve_vars_qb   = ['Aerodynamic Power', 'Power Coefficient', 'Thrust Coefficient', 'Rotational Speed', 'Pitch Angle BLD_1']
        
        pwr_curv_vars_of    = ["GenPwr", "RtFldCp", "RtFldCt", "RotSpeed", "BldPitch1"]
        rename_dict = dict(zip(pwr_curve_vars_qb, pwr_curv_vars_of))
        stats_pwrcrv   = stats_pwrcrv.rename(columns=rename_dict)
        sum_stats      = sum_stats.rename(columns=rename_dict)
        if len(U) > 1 and self.qb_vt['Turbine']['CONTROLLERTYPE'] > 0 and self.qb_vt['QSim']['DLCGenerator']:
            pp = PowerProduction(discrete_inputs['turbine_class'])
            AEP, perf_data = pp.AEP(stats_pwrcrv, U, pwr_curv_vars_of)

            # to avoid dimension missmatch, when a failed simulation is present
            for idx_out, u in enumerate(perf_data['U']):
                idx_sim = np.where(np.unique(U) == u)[0][0]
                outputs['P_out'][idx_sim] = perf_data['GenPwr']['mean'].iloc[idx_out] * 1.e3
                outputs['Cp_out'][idx_sim] = perf_data['RtFldCp']['mean'].iloc[idx_out]
                outputs['Ct_out'][idx_sim] = perf_data['RtFldCt']['mean'].iloc[idx_out]
                outputs['Omega_out'][idx_sim] = perf_data['RotSpeed']['mean'].iloc[idx_out]
                outputs['pitch_out'][idx_sim] = perf_data['BldPitch1']['mean'].iloc[idx_out]
            outputs['AEP'] = AEP

            if DLC_label_for_AEP == 'Custom':
                case_prob = np.array([dlc_generator.cases[i_case].probability for i_case in idx_pwrcrv], dtype=float)
                case_power = np.array(stats_pwrcrv['GenPwr']['mean'], dtype=float)
                valid_mask = np.isfinite(case_prob) & np.isfinite(case_power) & (case_prob > 0.0)

                if np.any(~valid_mask):
                    logger.warning(f'WARNING: Ignoring {np.count_nonzero(~valid_mask)} Custom AEP cases with invalid probability or power statistics.')
                    case_prob = case_prob[valid_mask]
                    case_power = case_power[valid_mask]

                active_prob_sum = np.sum(case_prob)
                if len(case_prob) == 0 or active_prob_sum <= 0.0:
                    logger.warning('WARNING: Valid Custom DLC probabilities were not available for AEP. Falling back to Weibull-based AEP weighting.')
                else:
                    if abs(active_prob_sum - 1.0) > 1.e-3:
                        logger.warning(f'WARNING: Active Custom AEP probabilities sum to {active_prob_sum:.6f}. Only using the active probability mass for AEP calculation.')
                    #case_prob /= active_prob_sum
                    outputs['AEP'] = np.sum(case_power * case_prob) * 24.0 * 365.0
        else:
            # If DLC 1.1 was run
            if len(stats_pwrcrv['RtFldCp']['mean']) == 1: 
                outputs['Cp_out'] = stats_pwrcrv['RtFldCp']['mean']
                outputs['Ct_out'] = stats_pwrcrv['RtFldCt']['mean']
                outputs['Omega_out'] = stats_pwrcrv['RotSpeed']['mean']
                outputs['pitch_out'] = stats_pwrcrv['BldPitch1']['mean']
                if self.qb_vt['Turbine']['CONTROLLERTYPE'] > 0:
                    outputs['AEP'] = stats_pwrcrv['GenPwr']['mean']
                    outputs['P_out'] = stats_pwrcrv['GenPwr']['mean'].iloc[0] * 1.e3
                logger.warning('WARNING: QBlade is run at a single wind speed. AEP cannot be estimated. Using average power instead.')
            else:
                outputs['Cp_out'] = sum_stats['RtFldCp']['mean'].mean()
                outputs['Ct_out'] = sum_stats['RtFldCt']['mean'].mean()
                outputs['Omega_out'] = sum_stats['RotSpeed']['mean'].mean()
                outputs['pitch_out'] = sum_stats['BldPitch1']['mean'].mean()
                if self.qb_vt['Turbine']['CONTROLLERTYPE'] > 0:
                    outputs['AEP'] = sum_stats['GenPwr']['mean'].mean()
                    outputs['P_out'] = sum_stats['GenPwr']['mean'].iloc[0] * 1.e3
                logger.warning('WARNING: QBlade is not run using DLC AEP, 1.1, or 1.2. AEP cannot be estimated. Using average power instead.')
        
        if len(U) > 0:
            for idx_u, u in enumerate(np.unique(U)):
                outputs['V_out'][idx_u] = np.unique(u)
        elif len(U) == 0 and self.qb_vt['QSim']['DLCGenerator']:
            outputs['V_out'] = dlc_generator.cases[0].URef
        else:
            outputs['V_out'] = sum_stats['X_g Inflow Vel. at Hub']['mean'].mean()

        return outputs
        
    def get_mooring_loading(self, sum_stats, inputs, outputs, modopt):
        for i in range(self.n_mooring_lines):
            channel = f"Abs. For. MOO line{i+1} - Floater"

            try:
                outputs["Max_MoorLineTension"][i] = (np.max(sum_stats[channel]["max"]) * 1000.0)

            except Exception as e:
                print(f'[WARNING] : Could not assign mooring loading for line {i+1}. Please make sure "{channel} [N]" is exported by QBlade.')
                print("[ERROR] ", str(e))
                raise RuntimeError(f'Missing required mooring ULS channel "{channel}"') from e

        return outputs


    def get_mooring_fatigue_load_sum(self, sum_stats, chan_time, outputs, dlc_generator, failed_sim_ids, turbine_class):
        if dlc_generator is None:
            raise ValueError("Mooring fatigue requires DLCGenerator fatigue cases.")

        m = float(self.mooring_fatigue_options.get("tn_m", 3.0))
        self._select_dlc_cases(dlc_generator)
        fatigue_case_ids = list(self._mooring_fatigue_case_ids)
        fatigue_weights = self._mooring_fatigue_probabilities(
            dlc_generator,
            fatigue_case_ids,
            self._mooring_fatigue_uses_custom_cases,
            turbine_class,
        )
        positive_probability = fatigue_weights > 0.0
        fatigue_case_ids = [case_id for case_id, include in zip(fatigue_case_ids, positive_probability) if include]
        fatigue_weights = fatigue_weights[positive_probability]

        if not fatigue_case_ids:
            raise ValueError("Mooring fatigue requires at least one DLC case with positive Custom or Weibull probability.")

        if self._mooring_fatigue_uses_custom_cases:
            logger.info("Mooring fatigue is using Custom DLC probabilities.")
        else:
            logger.warning(
                "No Custom DLCs are configured. Mooring fatigue is using Weibull wind-speed "
                "probabilities for all configured DLC cases without normalization."
            )

        case_to_row = self._timeseries_case_row_map(chan_time, dlc_generator.n_cases, failed_sim_ids)
        histories = []
        probabilities = []
        times = []
        used_case_ids = []

        for case_id, probability in zip(fatigue_case_ids, fatigue_weights):
            if case_id not in case_to_row:
                logger.warning('Skipping failed/missing QBlade mooring fatigue case %s without renormalizing its probability.', case_id)
                continue

            time_series = chan_time[case_to_row[case_id]]
            time = np.asarray(time_series["Time"], dtype=float)
            case_tensions = np.empty((self.n_mooring_lines, len(self.mooring_fatigue_stations), time.size))
            for i_line in range(self.n_mooring_lines):
                for i_station, station in enumerate(self.qblade_fatigue_stations_by_line[i_line]):
                    channel = (f"X_l For. MOO line{i_line+1} pos {station:.3f}")
                    if channel not in time_series:
                        raise KeyError(f'Missing QBlade mooring fatigue channel "{channel}".')
                    # QBlade_wrapper already converts force channels N -> kN.
                    case_tensions[i_line, i_station] = np.asarray(time_series[channel], dtype=float)
            histories.append(case_tensions)
            probabilities.append(float(probability))
            times.append(time)
            used_case_ids.append(case_id)

        outputs["mooring_fatigue_load_sum"] = fatigue_load_sum(histories, probabilities, times, m) if histories else np.zeros((self.n_mooring_lines, len(self.mooring_fatigue_stations)))

        # Per-case load sums, same function applied to one case at a time (probability applied after,
        # to avoid the probability-sum warning). Damage per case is computed with the current MBL
        # in _update_mooring_constraints, so it stays consistent when loads are frozen.
        self._mooring_fatigue_per_case = (
            np.asarray(used_case_ids, dtype=int),
            np.asarray(probabilities, dtype=float),
            np.stack([p * fatigue_load_sum([h], [1.0], [t], m) for h, p, t in zip(histories, probabilities, times)], axis=-1)
            if histories else np.zeros((self.n_mooring_lines, len(self.mooring_fatigue_stations), 0)),
        )

        return outputs

    def _update_mooring_constraints(self, inputs, outputs, discrete_outputs):
        mbl_n = np.asarray(inputs["mooring_MBL"], dtype=float)

        if mbl_n.size != self.n_mooring_lines:
            raise ValueError("mooring_MBL size does not match the number of mooring lines.")

        if np.any(~np.isfinite(mbl_n)) or np.any(mbl_n <= 0.0):
            raise ValueError("All mooring MBL values must be finite and positive.")

        # Existing ULS constraint: load frozen, current resistance updated.
        safety_factor = getattr(self, "mooring_uls_safety_factor", 2.4)
        outputs["moor_axial_load_ratio"] = safety_factor * np.asarray(outputs["Max_MoorLineTension"]) / mbl_n

        if not self.mooring_fatigue_active:
            return outputs

        lifetime = float(np.atleast_1d(inputs["lifetime"])[0])
        damage, constraint = fatigue_damage(
            outputs["mooring_fatigue_load_sum"],
            mbl_n,
            self.mooring_fatigue_options.get("tn_k", 316.0),
            self.mooring_fatigue_options.get("tn_m", 3.0),
            lifetime,
            self.mooring_fatigue_constraint_options.get("fatigue_design_factor", 3.0),
        )
        outputs["mooring_fatigue_damage"] = damage
        outputs["mooring_fatigue_constr"] = constraint

        if self._mooring_fatigue_per_case is not None:
            case_ids, probabilities, load_sum_per_case = self._mooring_fatigue_per_case
            discrete_outputs["mooring_fatigue_damage_per_case"] = np.stack(
                [
                    fatigue_damage(
                        load_sum_per_case[:, :, i], mbl_n,
                        self.mooring_fatigue_options.get("tn_k", 316.0),
                        self.mooring_fatigue_options.get("tn_m", 3.0),
                        lifetime, 1.0,
                    )[0]
                    for i in range(load_sum_per_case.shape[2])
                ],
                axis=-1,
            ) if load_sum_per_case.shape[2] else np.zeros(load_sum_per_case.shape)
            discrete_outputs["mooring_fatigue_case_ids"] = case_ids
            discrete_outputs["mooring_fatigue_probabilities"] = probabilities

        return outputs

    def get_rotor_loading(self, sum_stats, outputs):
            
            # this needs to be added to "ADDCHANNELS" input
        try:
            #outputs['AeroThrust'] = np.max(sum_stats['Aerodynamic Thrust']['max'])
            outputs['AeroThrust'] = np.max(sum_stats['Aerodynamic Thrust']['mean'])
            outputs['max_AeroThrust_ratio'] = 0.1
        except Exception as e: 
            outputs['AeroThrust'] = 0
            outputs['max_AeroThrust_ratio'] = 0
            print('[WARNING] : Could not assign value for "Aerodynamic Thrust". Please Make sure to add "Aerodynamic Thrust [N]" to "ADDCHANNELS" in "modeling options" file. ')
            print('[ERROR] ', str(e))

        return outputs
        
    def get_blade_loading(self, sum_stats, extreme_table, inputs, outputs):
            
        """
        Find the spanwise loading along the blade span.

        Parameters
        ----------
        sum_stats : pd.DataFrame
        extreme_table : dict
        """

        # Determine maximum deflection magnitudes
        if self.n_blades == 2:
            defl_mag = [max(sum_stats['X_c Tip Trl.Def. (OOP) BLD_1']['max']), max(sum_stats['X_c Tip Trl.Def. (OOP) BLD_2']['max'])]
        else:
            defl_mag = [max(sum_stats['X_c Tip Trl.Def. (OOP) BLD_1']['max']), max(sum_stats['X_c Tip Trl.Def. (OOP) BLD_2']['max']), max(sum_stats['X_c Tip Trl.Def. (OOP) BLD_3']['max'])]
        # Get the maximum out of plane blade deflection
        outputs["max_TipDxc"] = np.max(defl_mag)

        # Return moments around x and y and axial force along blade span at instance of largest flapwise bending moment at each node
        My_chans = ["Y_b RootBend. Mom. BLD_", "Y_l Mom. BLD_ pos 0.100", "Y_l Mom. BLD_ pos 0.200", "Y_l Mom. BLD_ pos 0.300", "Y_l Mom. BLD_ pos 0.400", "Y_l Mom. BLD_ pos 0.500", "Y_l Mom. BLD_ pos 0.600", "Y_l Mom. BLD_ pos 0.700", "Y_l Mom. BLD_ pos 0.800", "Y_l Mom. BLD_ pos 0.900"]
        Mx_chans = ["X_b RootBend. Mom. BLD_", "X_l Mom. BLD_ pos 0.100", "X_l Mom. BLD_ pos 0.200", "X_l Mom. BLD_ pos 0.300", "X_l Mom. BLD_ pos 0.400", "X_l Mom. BLD_ pos 0.500", "X_l Mom. BLD_ pos 0.600", "X_l Mom. BLD_ pos 0.700", "X_l Mom. BLD_ pos 0.800", "X_l Mom. BLD_ pos 0.900"]
        Fz_chans = ["Z_b Root For. BLD_", "Z_l For. BLD_ pos 0.100", "Z_l For. BLD_ pos 0.200", "Z_l For. BLD_ pos 0.300", "Z_l For. BLD_ pos 0.400", "Z_l For. BLD_ pos 0.500", "Z_l For. BLD_ pos 0.600", "Z_l For. BLD_ pos 0.700", "Z_l For. BLD_ pos 0.800", "Z_l For. BLD_ pos 0.900"]
            
        Fz = []
        Mx = []
        My = []
        for My_chan,Mx_chan,Fz_chan in zip(My_chans, Mx_chans, Fz_chans):
            if self.n_blades == 2:
                idx_BLD = My_chan.index('BLD_')
                My_chan_bld1 = My_chan[:idx_BLD+4] + '1' + My_chan[idx_BLD+4:]
                My_chan_bld2 = My_chan[:idx_BLD+4] + '2' + My_chan[idx_BLD+4:]
            else:
                idx_BLD = My_chan.index('BLD_')
                My_chan_bld1 = My_chan[:idx_BLD+4] + '1' + My_chan[idx_BLD+4:]
                My_chan_bld2 = My_chan[:idx_BLD+4] + '2' + My_chan[idx_BLD+4:]
                My_chan_bld3 = My_chan[:idx_BLD+4] + '3' + My_chan[idx_BLD+4:]
                bld_idx_max = np.argmax([max(sum_stats[My_chan_bld1]['max']), max(sum_stats[My_chan_bld2]['max']), max(sum_stats[My_chan_bld3]['max'])])
                # TODO what about Mz here?
                My_max_chan = My_chan[:idx_BLD+4] + str(bld_idx_max+1) + My_chan[idx_BLD+4:]
                My.append(extreme_table[My_max_chan][np.argmax(sum_stats[My_max_chan]['max'])][My_chan[:idx_BLD+4] + str(bld_idx_max+1) + My_chan[idx_BLD+4:]])
                Mx.append(extreme_table[My_max_chan][np.argmax(sum_stats[My_max_chan]['max'])][Mx_chan[:idx_BLD+4] + str(bld_idx_max+1) + Mx_chan[idx_BLD+4:]])
                Fz.append(extreme_table[My_max_chan][np.argmax(sum_stats[My_max_chan]['max'])][Fz_chan[:idx_BLD+4] + str(bld_idx_max+1) + Fz_chan[idx_BLD+4:]])


        if np.any(np.isnan(Fz)):
            logger.warning('WARNING: nans found in Fz extremes')
            Fz[np.isnan(Fz)] = 0.0
        if np.any(np.isnan(Mx)):
            logger.warning('WARNING: nans found in Mx extremes')
            Mx[np.isnan(Mx)] = 0.0
        if np.any(np.isnan(My)):
            logger.warning('WARNING: nans found in My extremes')
            My[np.isnan(My)] = 0.0
        
        blade_grid_local = np.linspace(0,0.9,10) * inputs['ref_axis_blade'][-1,2]
        blade_grid = np.hstack((blade_grid_local + inputs['Rhub'], inputs['Rtip']))
        spline_Fz = PchipInterpolator(blade_grid, np.hstack((Fz, 0.)))
        spline_Mx = PchipInterpolator(blade_grid, np.hstack((Mx, 0.)))
        spline_My = PchipInterpolator(blade_grid, np.hstack((My, 0.)))

        r = inputs['r']
        Fz_out = spline_Fz(r).flatten()
        Mx_out = spline_Mx(r).flatten()
        My_out = spline_My(r).flatten()

        outputs['blade_maxTD_Mx'] = Mx_out
        outputs['blade_maxTD_My'] = My_out
        outputs['blade_maxTD_Fz'] = Fz_out

        # Determine maximum root moment
        if self.n_blades == 2:
            blade_root_flap_moment = max([max(sum_stats['Y_b RootBend. Mom. BLD_1']['max']), max(sum_stats['Y_b RootBend. Mom. BLD_2']['max'])])
            blade_root_oop_moment  = max([max(sum_stats['Y_c RootBend. Mom. (OOP) BLD_1']['max']), max(sum_stats['Y_c RootBend. Mom. (OOP) BLD_2']['max'])])
            blade_root_tors_moment  = max([max(sum_stats['Z_b RootBend. Mom. BLD_1']['max']), max(sum_stats['Z_b RootBend. Mom. BLD_2']['max'])])
        else:
            blade_root_flap_moment = max([max(sum_stats['Y_b RootBend. Mom. BLD_1']['max']), max(sum_stats['Y_b RootBend. Mom. BLD_2']['max']), max(sum_stats['Y_b RootBend. Mom. BLD_3']['max'])])
            blade_root_oop_moment  = max([max(sum_stats['Y_c RootBend. Mom. (OOP) BLD_1']['max']), max(sum_stats['Y_c RootBend. Mom. (OOP) BLD_2']['max']), max(sum_stats['Y_c RootBend. Mom. (OOP) BLD_3']['max'])])
            blade_root_tors_moment  = max([max(sum_stats['Z_b RootBend. Mom. BLD_1']['max']), max(sum_stats['Z_b RootBend. Mom. BLD_2']['max']), max(sum_stats['Z_b RootBend. Mom. BLD_3']['max'])])
        
        outputs['max_RootMyb'] = blade_root_flap_moment
        outputs['max_RootMyc'] = blade_root_oop_moment
        outputs['max_RootMzb'] = blade_root_tors_moment

        ## Get hub moments and forces in the non-rotating frame
        outputs['hub_Fxyz'] = np.array([extreme_table['LSShftF'][np.argmax(sum_stats['LSShftF']['max'])]['X_s For. Shaft Const.'],
                                    extreme_table['LSShftF'][np.argmax(sum_stats['LSShftF']['max'])]['Y_s For. Shaft Const.'],
                                    extreme_table['LSShftF'][np.argmax(sum_stats['LSShftF']['max'])]['Z_s For. Shaft Const.']]) # TODO why the scalin if already in kN*1.e3
        outputs['hub_Mxyz'] = np.array([extreme_table['LSShftM'][np.argmax(sum_stats['LSShftM']['max'])]['X_s Mom. Shaft Const.'],
                                    extreme_table['LSShftM'][np.argmax(sum_stats['LSShftM']['max'])]['Y_s Mom. Shaft Const.'],
                                    extreme_table['LSShftM'][np.argmax(sum_stats['LSShftM']['max'])]['Z_s Mom. Shaft Const.']]) # TODO why the scalin if already in kN*1.e3
        
        ## Post process aerodynamic data
        # Angles of attack - max, std, mean
        blade1_chans_aoa = ["Angle of Attack BLD_1 pos 0.100", "Angle of Attack BLD_1 pos 0.200", "Angle of Attack BLD_1 pos 0.300", "Angle of Attack BLD_1 pos 0.400", "Angle of Attack BLD_1 pos 0.500", "Angle of Attack BLD_1 pos 0.600", "Angle of Attack BLD_1 pos 0.700", "Angle of Attack BLD_1 pos 0.800", "Angle of Attack BLD_1 pos 0.900"]
        blade2_chans_aoa = ["Angle of Attack BLD_2 pos 0.100", "Angle of Attack BLD_2 pos 0.200", "Angle of Attack BLD_2 pos 0.300", "Angle of Attack BLD_2 pos 0.400", "Angle of Attack BLD_2 pos 0.500", "Angle of Attack BLD_2 pos 0.600", "Angle of Attack BLD_2 pos 0.700", "Angle of Attack BLD_2 pos 0.800", "Angle of Attack BLD_2 pos 0.900"]
        
        aoa_max_B1  = [np.max(sum_stats[var]['max'])    for var in blade1_chans_aoa]
        aoa_mean_B1 = [np.mean(sum_stats[var]['mean'])  for var in blade1_chans_aoa]
        aoa_std_B1  = [np.mean(sum_stats[var]['std'])   for var in blade1_chans_aoa]
        aoa_max_B2  = [np.max(sum_stats[var]['max'])    for var in blade2_chans_aoa]
        aoa_mean_B2 = [np.mean(sum_stats[var]['mean'])  for var in blade2_chans_aoa]
        aoa_std_B2  = [np.mean(sum_stats[var]['std'])   for var in blade2_chans_aoa]
        if self.n_blades == 2:
            spline_aoa_max      = PchipInterpolator(self.R_out_AD, np.max([aoa_max_B1, aoa_max_B2], axis=0))
            spline_aoa_std      = PchipInterpolator(self.R_out_AD, np.mean([aoa_std_B1, aoa_std_B2], axis=0))
            spline_aoa_mean     = PchipInterpolator(self.R_out_AD, np.mean([aoa_mean_B1, aoa_mean_B2], axis=0))
        elif self.n_blades == 3:
            blade3_chans_aoa = ["Angle of Attack BLD_3 pos 0.100", "Angle of Attack BLD_3 pos 0.200", "Angle of Attack BLD_3 pos 0.300", "Angle of Attack BLD_3 pos 0.400", "Angle of Attack BLD_3 pos 0.500", "Angle of Attack BLD_3 pos 0.600", "Angle of Attack BLD_3 pos 0.700", "Angle of Attack BLD_3 pos 0.800", "Angle of Attack BLD_3 pos 0.900"]
            aoa_max_B3          = [np.max(sum_stats[var]['max'])    for var in blade3_chans_aoa]
            aoa_mean_B3         = [np.mean(sum_stats[var]['mean'])  for var in blade3_chans_aoa]
            aoa_std_B3          = [np.mean(sum_stats[var]['std'])   for var in blade3_chans_aoa]
            spline_aoa_max      = PchipInterpolator(self.R_out_AD, np.max([aoa_max_B1, aoa_max_B2, aoa_max_B3], axis=0))
            spline_aoa_std      = PchipInterpolator(self.R_out_AD, np.mean([aoa_max_B1, aoa_std_B2, aoa_std_B3], axis=0))
            spline_aoa_mean     = PchipInterpolator(self.R_out_AD, np.mean([aoa_mean_B1, aoa_mean_B2, aoa_mean_B3], axis=0))
        else:
            raise Exception('The calculations only support 2 or 3 bladed rotors')

        outputs['max_aoa']  = spline_aoa_max(r)
        outputs['std_aoa']  = spline_aoa_std(r)
        outputs['mean_aoa'] = spline_aoa_mean(r)

        return outputs

    def get_tower_loading(self, sum_stats, extreme_table, inputs, outputs):
        """
        Find the loading along the tower height.

        Parameters
        ----------
        sum_stats : pd.DataFrame
        extreme_table : dict
        """
        tower_chans_Fx = ["X_tb For. TWR Bot. Constr.", "X_l For. TWR pos 0.100", "X_l For. TWR pos 0.200", "X_l For. TWR pos 0.300", "X_l For. TWR pos 0.400", "X_l For. TWR pos 0.500", "X_l For. TWR pos 0.600", "X_l For. TWR pos 0.700", "X_l For. TWR pos 0.800", "X_l For. TWR pos 0.900", "X_tt For. TWR Top Constr."]
        tower_chans_Fy = ["Y_tb For. TWR Bot. Constr.", "Y_l For. TWR pos 0.100", "Y_l For. TWR pos 0.200", "Y_l For. TWR pos 0.300", "Y_l For. TWR pos 0.400", "Y_l For. TWR pos 0.500", "Y_l For. TWR pos 0.600", "Y_l For. TWR pos 0.700", "Y_l For. TWR pos 0.800", "Y_l For. TWR pos 0.900", "Y_tt For. TWR Top Constr."]
        tower_chans_Fz = ["Z_tb For. TWR Bot. Constr.", "Z_l For. TWR pos 0.100", "Z_l For. TWR pos 0.200", "Z_l For. TWR pos 0.300", "Z_l For. TWR pos 0.400", "Z_l For. TWR pos 0.500", "Z_l For. TWR pos 0.600", "Z_l For. TWR pos 0.700", "Z_l For. TWR pos 0.800", "Z_l For. TWR pos 0.900", "Z_tt For. TWR Top Constr."]
        tower_chans_Mx = ["X_tb Mom. TWR Bot. Constr.", "X_l Mom. TWR pos 0.100", "X_l Mom. TWR pos 0.200", "X_l Mom. TWR pos 0.300", "X_l Mom. TWR pos 0.400", "X_l Mom. TWR pos 0.500", "X_l Mom. TWR pos 0.600", "X_l Mom. TWR pos 0.700", "X_l Mom. TWR pos 0.800", "X_l Mom. TWR pos 0.900", "X_tt Mom. TWR Top Constr."]
        tower_chans_My = ["Y_tb Mom. TWR Bot. Constr.", "Y_l Mom. TWR pos 0.100", "Y_l Mom. TWR pos 0.200", "Y_l Mom. TWR pos 0.300", "Y_l Mom. TWR pos 0.400", "Y_l Mom. TWR pos 0.500", "Y_l Mom. TWR pos 0.600", "Y_l Mom. TWR pos 0.700", "Y_l Mom. TWR pos 0.800", "Y_l Mom. TWR pos 0.900", "Y_tt Mom. TWR Top Constr."]
        tower_chans_Mz = ["Z_tb Mom. TWR Bot. Constr.", "Z_l Mom. TWR pos 0.100", "Z_l Mom. TWR pos 0.200", "Z_l Mom. TWR pos 0.300", "Z_l Mom. TWR pos 0.400", "Z_l Mom. TWR pos 0.500", "Z_l Mom. TWR pos 0.600", "Z_l Mom. TWR pos 0.700", "Z_l Mom. TWR pos 0.800", "Z_l Mom. TWR pos 0.900", "Z_tt Mom. TWR Top Constr."]

        fatb_max_chan   = "Y_tb Mom. TWR Bot. Constr."

        # Get the maximum fore-aft moment at tower base, 
        # We use OF channel naming convention from here on out to be able to use the standard constraint convetnions
        outputs["max_TwrBsMyt"] = np.max(sum_stats[fatb_max_chan]['max'])
        outputs["max_XtbMom"] = np.max(sum_stats["X_tb Mom. TWR Bot. Constr."]['max'])
        outputs["max_YtbMom"] = np.max(sum_stats["Y_tb Mom. TWR Bot. Constr."]['max'])
        outputs["max_ZtbMom"] = np.max(sum_stats["Z_tb Mom. TWR Bot. Constr."]['max'])
        outputs["max_TwrBsMyt_ratio"] = np.max(sum_stats[fatb_max_chan]['max'])/self.options['opt_options']['constraints']['control']['Max_TwrBsMyt']['max']
        # Return forces and moments along tower height at instance of largest fore-aft tower base moment
        Fx = [extreme_table[fatb_max_chan][np.argmax(sum_stats[fatb_max_chan]['max'])][var] for var in tower_chans_Fx]
        Fy = [extreme_table[fatb_max_chan][np.argmax(sum_stats[fatb_max_chan]['max'])][var] for var in tower_chans_Fy]
        Fz = [extreme_table[fatb_max_chan][np.argmax(sum_stats[fatb_max_chan]['max'])][var] for var in tower_chans_Fz]
        Mx = [extreme_table[fatb_max_chan][np.argmax(sum_stats[fatb_max_chan]['max'])][var] for var in tower_chans_Mx]
        My = [extreme_table[fatb_max_chan][np.argmax(sum_stats[fatb_max_chan]['max'])][var] for var in tower_chans_My]
        Mz = [extreme_table[fatb_max_chan][np.argmax(sum_stats[fatb_max_chan]['max'])][var] for var in tower_chans_Mz]

        # Spline results on tower basic grid
        tower_grid = np.linspace(0,1,11) # we require this spacing for WEIS/QBlade
        spline_Fx      = PchipInterpolator(tower_grid, Fx)
        spline_Fy      = PchipInterpolator(tower_grid, Fy)
        spline_Fz      = PchipInterpolator(tower_grid, Fz)
        spline_Mx      = PchipInterpolator(tower_grid, Mx)
        spline_My      = PchipInterpolator(tower_grid, My)
        spline_Mz      = PchipInterpolator(tower_grid, Mz)

        z_full = inputs['tower_z_full']
        z_sec, _ = util.nodal2sectional(z_full)
        z = (z_sec - z_sec[0]) / (z_sec[-1] - z_sec[0])

        outputs['tower_maxMy_Fx'] = spline_Fx(z)
        outputs['tower_maxMy_Fy'] = spline_Fy(z)
        outputs['tower_maxMy_Fz'] = spline_Fz(z)
        outputs['tower_maxMy_Mx'] = spline_Mx(z)
        outputs['tower_maxMy_My'] = spline_My(z)
        outputs['tower_maxMy_Mz'] = spline_Mz(z)
        
        return outputs

    def get_monopile_loading(self, sum_stats, extreme_table, inputs, outputs):
        """
        Find the loading along the monopile length.

        Parameters
        ----------
        sum_stats : pd.DataFrame
        extreme_table : dict
        """

        monopile_chans_Fx = []
        monopile_chans_Fy = []
        monopile_chans_Fz = []
        monopile_chans_Mx = []
        monopile_chans_My = []
        monopile_chans_Mz = []
        
        for idx, member in enumerate (self.qb_vt['QBladeOcean']['SUB_Sensors']):
            if idx == len(self.qb_vt['QBladeOcean']['SUB_Sensors']) - 1:
                rel_member_pos = 1
            else:
                rel_member_pos = 0
            monopile_chans_Fx += [f"X_l For. SUB_member_{member-1} pos {rel_member_pos:.3f}"]
            monopile_chans_Fy += [f"Y_l For. SUB_member_{member-1} pos {rel_member_pos:.3f}"]
            monopile_chans_Fz += [f"Z_l For. SUB_member_{member-1} pos {rel_member_pos:.3f}"]
            monopile_chans_Mx += [f"X_l Mom. SUB_member_{member-1} pos {rel_member_pos:.3f}"]
            monopile_chans_My += [f"Y_l Mom. SUB_member_{member-1} pos {rel_member_pos:.3f}"]
            monopile_chans_Mz += [f"Z_l Mom. SUB_member_{member-1} pos {rel_member_pos:.3f}"]

        max_chan   = "Y_l Mom. SUB_member_0 pos 0.000"

        # # Get the maximum of signal M1N1MKye
        outputs["max_M1N1MKye"] = np.max(sum_stats[max_chan]['max'])
        # # Return forces and moments along monopile at instance of largest fore-aft tower base moment
        Fx = [extreme_table[max_chan][np.argmax(sum_stats[max_chan]['max'])][var] for var in monopile_chans_Fx]
        Fy = [extreme_table[max_chan][np.argmax(sum_stats[max_chan]['max'])][var] for var in monopile_chans_Fy]
        Fz = [extreme_table[max_chan][np.argmax(sum_stats[max_chan]['max'])][var] for var in monopile_chans_Fz]
        Mx = [extreme_table[max_chan][np.argmax(sum_stats[max_chan]['max'])][var] for var in monopile_chans_Mx]
        My = [extreme_table[max_chan][np.argmax(sum_stats[max_chan]['max'])][var] for var in monopile_chans_My]
        Mz = [extreme_table[max_chan][np.argmax(sum_stats[max_chan]['max'])][var] for var in monopile_chans_Mz]

        # # Spline results on grid of channel locations along the monopile
        spline_Fx      = PchipInterpolator(self.Z_out_QBO_mpl, Fx)
        spline_Fy      = PchipInterpolator(self.Z_out_QBO_mpl, Fy)
        spline_Fz      = PchipInterpolator(self.Z_out_QBO_mpl, Fz)
        spline_Mx      = PchipInterpolator(self.Z_out_QBO_mpl, Mx)
        spline_My      = PchipInterpolator(self.Z_out_QBO_mpl, My)
        spline_Mz      = PchipInterpolator(self.Z_out_QBO_mpl, Mz)

        z_full = inputs['monopile_z_full']
        z_sec, _ = util.nodal2sectional(z_full)
        z = (z_sec - z_sec[0]) / (z_sec[-1] - z_sec[0])

        # QBladeOcean reports in N, but ElastoDyn and units here report in kN, so scale by 0.001
        outputs['monopile_maxMy_Fx'] = 1e-3*spline_Fx(z)
        outputs['monopile_maxMy_Fy'] = 1e-3*spline_Fy(z)
        outputs['monopile_maxMy_Fz'] = 1e-3*spline_Fz(z)
        outputs['monopile_maxMy_Mx'] = 1e-3*spline_Mx(z)
        outputs['monopile_maxMy_My'] = 1e-3*spline_My(z)
        outputs['monopile_maxMy_Mz'] = 1e-3*spline_Mz(z)

        return outputs
    
    def get_control_measures(self, sum_stats, chan_time, inputs, outputs):
        '''
        calculate control measures:
            - rotor_overspeed

        given:
            - sum_stats : pd.DataFrame
        '''

        # rotor overspeed
        outputs['rotor_overspeed'] = (np.max(sum_stats['HSS Rpm']['max']) * np.pi/30. / self.qb_vt['DISCON_in']['PC_RefSpd'] ) - 1.0

        # nacelle accelleration
        outputs['max_nac_accel'] = sum_stats['NcIMUTA']['max'].max()

        # Max pitch rate
        max_pitch_rates = np.r_[sum_stats['Pitch Vel. BLD_1']['max'],sum_stats['Pitch Vel. BLD_2']['max'],sum_stats['Pitch Vel. BLD_3']['max']]
        outputs['max_pitch_rate_sim'] = max(max_pitch_rates)  / np.rad2deg(self.qb_vt['DISCON_in']['PC_MaxRat'])        # normalize by ROSCO pitch rate

        # pitch travel and duty cycle
        if self.options['modeling_options']['General']['qblade_configuration']['keep_time']: # TODO keep time is a dummy variable in QBlade for now
            tot_time = 0
            tot_travel = 0
            num_dir_changes = 0
            for i_ts, ts in enumerate(chan_time):
                t_span = ts['Time'][-1] - ts['Time'][0]
                for i_blade in range(self.qb_vt['Main']['NUMBLD']):
                    ts[f'dBldPitch{i_blade+1}'] = np.r_[0,np.diff(ts[f'Pitch Angle BLD_{i_blade+1}'])] / self.qb_vt['QSim']['TIMESTEP']

                    time_ind = ts['Time'] >= ts['Time'][0]

                    # total time
                    tot_time += t_span

                    # total pitch travel (\int |\dot{\frac{d\theta}{dt}| dt)
                    tot_travel += np.trapz(np.abs(ts[f'dBldPitch{i_blade+1}'])[time_ind], x=ts['Time'][time_ind])

                    # number of direction changes on each blade
                    num_dir_changes += np.sum(np.abs(np.diff(np.sign(ts[f'dBldPitch{i_blade+1}'][time_ind])))) / 2

            # Normalize by number of blades, total time
            avg_travel_per_sec = tot_travel / self.qb_vt['Main']['NUMBLD']  / tot_time
            outputs['avg_pitch_travel'] = avg_travel_per_sec

            dir_change_per_sec = num_dir_changes / self.qb_vt['Main']['NUMBLD']  / tot_time
            outputs['pitch_duty_cycle'] = dir_change_per_sec
        else:
            logger.warning('openmdao_qblade warning: avg_pitch_travel, and pitch_duty_cycle require keep_time = True')

        return outputs
    
    def get_floating_measures(self, sum_stats, chan_time, inputs, outputs):
        '''
        calculate floating measures:
            - Std_PtfmPitch (max over all dlcs if constraint, mean otheriwse)
            - Max_PtfmPitch

        given:
            - sum_stats : pd.DataFrame
        '''

        if self.options['opt_options']['constraints']['control']['Std_PtfmPitch']['flag']:
            outputs['Std_PtfmPitch'] = np.max(sum_stats['NP Pitch Y_l']['std'])
        else:
            outputs['Std_PtfmPitch'] = np.mean(sum_stats['NP Pitch Y_l']['std'])

        outputs['Max_PtfmPitch'] = max(np.max(sum_stats['NP Pitch Y_l']['max']), -np.min(sum_stats['NP Pitch Y_l']['min']))
        outputs['Max_PtfmRoll'] = max(np.max(sum_stats['NP Roll X_l']['max']), -np.min(sum_stats['NP Roll X_l']['min']))
        outputs['Mean_PtfmPitch']  = np.max(sum_stats['NP Pitch Y_l']['mean'])

        max_offset_ts = 0 #modfied, added
        outputs['Max_Offset'] = 0 #modfied, added
        
        # Max platform offset        
        for timeseries in chan_time:
            max_offset_ts = np.sqrt(timeseries['NP Trans. X_g']**2 + timeseries['NP Trans. Y_g']**2).max()
            outputs['Max_Offset'] = max(outputs['Max_Offset'], max_offset_ts)  #modfied

        # Minimum feasible line length at the largest positive simulated surge.
        # Each vessel endpoint translates with the platform while fixed anchor
        # endpoints remain in place.  This is evaluated line-by-line because a
        # surge in +X increases the distance to each of three radial anchors by
        # a different amount.
        if (self.options['modeling_options']['flags']['mooring']
                and not self.options['modeling_options']['QBlade']['from_qblade']):
            surge_max = max(
                float(np.max(np.asarray(timeseries['NP Trans. X_g'], dtype=float)))
                for timeseries in chan_time
            )
            mooropt = self.options['modeling_options']['mooring']
            node_indices = {name: i for i, name in enumerate(mooropt['node_names'])}
            node_positions = np.asarray(inputs['nodes_location_full'], dtype=float).copy()
            vessel_nodes = np.asarray(mooropt['node_type']) == 'vessel'
            node_positions[vessel_nodes, 0] += surge_max

            endpoint_1 = np.asarray([node_indices[name] for name in mooropt['node1']], dtype=int)
            endpoint_2 = np.asarray([node_indices[name] for name in mooropt['node2']], dtype=int)
            L_min = np.linalg.norm(node_positions[endpoint_2] - node_positions[endpoint_1], axis=1)
            if np.any(L_min <= 0.0):
                raise ValueError('Mooring-line endpoint distance must be positive at maximum surge.')
            outputs['constr_mooring_length_at_max_surge'] = (
                np.asarray(inputs['unstretched_length'], dtype=float) / L_min
            )
            
        return outputs

    def calc_fractional_curved_length(self, control_points):
        # function returns the total curved blade length and the fractional length at each control point
        distances = np.diff(control_points, axis=0)
        segment_lengths = np.sqrt(np.sum(distances**2, axis=1))
        cumulative_lengths = np.insert(np.cumsum(segment_lengths), 0, 0)
        curved_length = cumulative_lengths[-1]
        fractional_length = cumulative_lengths/curved_length
        return curved_length, fractional_length
    
    def calculate_num_samples(self, distance):
        if distance <= 1.0:
            return 2
        elif distance <= 10.0:
            return int(np.ceil(distance / 1.0))
        elif distance <= 25.0:
            return int(np.ceil(distance / 2.0))
        elif distance <= 50.0:
            return int(np.ceil(distance / 5.0))
        else:
            return int(np.ceil(distance / 10.0))
        
    def validate_stations(self, station_array, component):
        required_stations = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        missing_stations = [station for station in required_stations if station not in station_array]
        if missing_stations:
            raise ValueError(f"{component} is missing the following required stations: {missing_stations}, please modify the modeling file accordingly")
        
    def save_iterations(self,summ_stats,DELs,discrete_outputs):

        # Make iteration directory
        save_dir = os.path.join(self.QBLADE_runDirectory,'iteration_'+str(self.qb_inumber))
        os.makedirs(save_dir, exist_ok=True)

        # Save dataframes as pickles
        summ_stats.to_pickle(os.path.join(save_dir,'summary_stats.p'))
        DELs.to_pickle(os.path.join(save_dir,'DELs.p'))

        # Save qb_vt as pickle
        with open(os.path.join(save_dir,'qb_vt.p'), 'wb') as f:
            pickle.dump(self.qb_vt,f)

        discrete_outputs['ts_out_dir'] = save_dir

    # ------------------------------------------------------------------
    # Tower fatigue metadata helpers
    # These methods are called only when modeling_options["TowerFatigue"]["flag"]
    # is True.  They have no side effects when not called.
    # ------------------------------------------------------------------

    def _get_qblade_tower_fatigue_stations(self):
        """Return normalized intermediate tower stations from qb_vt.

        Source: self.qb_vt["Main"]["TWR"] — the same array used by
        output_channels() to request distributed tower load channels.

        Accepts the full normalized tower grid including endpoints 0.0 and
        1.0, which is the established convention in this repository.  Endpoints
        are stripped internally: bottom (0.0) and top (1.0) are handled by the
        downstream channel builders using the same Bot.Constr / Top Constr
        channels as the existing non-fatigue tower-loading workflow.
        """
        stations = np.asarray(self.qb_vt["Main"]["TWR"], dtype=float).ravel()

        if stations.size == 0:
            raise ValueError(
                "Tower fatigue stations (qb_vt['Main']['TWR']) must be a "
                "non-empty array."
            )

        if not np.all(np.isfinite(stations)):
            raise ValueError(
                "Tower fatigue stations (qb_vt['Main']['TWR']) contain "
                "non-finite values."
            )

        tol = 1.0e-9

        out_of_range = (stations < -tol) | (stations > 1.0 + tol)
        if np.any(out_of_range):
            raise ValueError(
                "Tower fatigue stations (qb_vt['Main']['TWR']) must lie in "
                "the closed interval [0, 1]. Values 0.0 and 1.0 are allowed "
                "and are handled using QBlade bottom/top constraint channels. "
                f"Out-of-range values: {stations[out_of_range].tolist()}"
            )

        stations = np.clip(stations, 0.0, 1.0)
        stations = np.unique(stations)

        # Keep only intermediate stations. Bottom and top are added separately
        # by the TowerFatigue channel builders using the same Bot.Constr /
        # Top Constr convention as the existing QBlade tower-loading workflow.
        internal = stations[(stations > tol) & (stations < 1.0 - tol)]

        if internal.size == 0:
            raise ValueError(
                "TowerFatigue requires at least one intermediate tower station "
                "strictly between 0.0 and 1.0 in qb_vt['Main']['TWR']. "
                "Endpoints 0.0 and 1.0 are valid but are handled separately "
                "through QBlade bottom/top constraint channels."
            )

        return internal

    def _build_qblade_tower_fatigue_required_channels(self):
        """Return the flat list of QBlade channel names needed for tower fatigue.

        The names match exactly what QBlade stores in the timeseries dicts
        (without units — QBlade strips units from column names in the
        timeseries data structure).
        """
        stations = self._get_qblade_tower_fatigue_stations()

        channels = []
        # Bottom constraint node (normalized position 0.0)
        channels.append("Z_tb For. TWR Bot. Constr.")
        channels.append("X_tb Mom. TWR Bot. Constr.")
        channels.append("Y_tb Mom. TWR Bot. Constr.")
        # Intermediate stations
        for s in stations:
            channels.append(f"Z_l For. TWR pos {s:.3f}")
            channels.append(f"X_l Mom. TWR pos {s:.3f}")
            channels.append(f"Y_l Mom. TWR pos {s:.3f}")
        # Top constraint node (normalized position 1.0)
        channels.append("Z_tt For. TWR Top Constr.")
        channels.append("X_tt Mom. TWR Top Constr.")
        channels.append("Y_tt Mom. TWR Top Constr.")
        return channels

    def _build_qblade_tower_fatigue_load_channels(self):
        """Return the tower_fatigue_load_channels list for TowerFatiguePostFrame.

        Each entry maps one normalized tower position to the three exact QBlade
        channel names (Fz, Mx, My) present in the saved .p timeseries files.

        Positions: [0.0] + intermediate stations + [1.0].

        Unit note
        ---------
        QBlade_wrapper.scale_channels() converts all force channels from N to kN
        and all moment channels from Nm to kNm before the timeseries are stored in
        the .p files.  ``scale_to_si`` carries the factor that TowerFatiguePostFrame
        must multiply raw .p values by to obtain SI loads (N and N*m):

            kN  * 1e3 = N
            kNm * 1e3 = N*m

        A future OpenFAST metadata builder should set scale_to_si to 1.0 if its
        .p files already contain loads in N and N*m.
        """
        stations = self._get_qblade_tower_fatigue_stations()
        positions = [0.0] + list(stations) + [1.0]

        fz_names = (
            ["Z_tb For. TWR Bot. Constr."]
            + [f"Z_l For. TWR pos {s:.3f}" for s in stations]
            + ["Z_tt For. TWR Top Constr."]
        )
        mx_names = (
            ["X_tb Mom. TWR Bot. Constr."]
            + [f"X_l Mom. TWR pos {s:.3f}" for s in stations]
            + ["X_tt Mom. TWR Top Constr."]
        )
        my_names = (
            ["Y_tb Mom. TWR Bot. Constr."]
            + [f"Y_l Mom. TWR pos {s:.3f}" for s in stations]
            + ["Y_tt Mom. TWR Top Constr."]
        )

        # QBlade stores forces in kN and moments in kNm.
        # TowerFatiguePostFrame requires SI: N and N*m.
        _scale_to_si = {"Fz": 1.0e3, "Mx": 1.0e3, "My": 1.0e3}
        _units = {"Fz": "kN", "Mx": "kNm", "My": "kNm"}

        load_channels = []
        for pos, fz, mx, my in zip(positions, fz_names, mx_names, my_names):
            load_channels.append({
                "twr_sec_pos": float(pos),
                "keys": {"Fz": fz, "Mx": mx, "My": my},
                "scale_to_si": dict(_scale_to_si),
                "units": dict(_units),
            })
        return load_channels

    # ------------------------------------------------------------------

    def save_timeseries(self,chan_time, dlc_generator, failed_sim_ids):

        # Make iteration directory
        save_dir = os.path.join(self.QBLADE_runDirectory,'iteration_'+str(self.qb_inumber),'timeseries')
        os.makedirs(save_dir, exist_ok=True)

        channels_no_unit = []
        # load filter file
        qbtoweis_filter = os.path.join(os.path.dirname(self.options['opt_options']['fname_input_analysis']), self.options['modeling_options']['General']['qblade_configuration']['qbtoweis_output_filter'])
        if qbtoweis_filter is not None and os.path.isfile(qbtoweis_filter):
            channels = pd.read_csv(qbtoweis_filter, header=None)
            channels = channels.iloc[:, 0].tolist()

            # Remove the unit from the channel names
            for idx, channel in enumerate(channels):
                
                if "  [" in channel:
                    split_string = channel.split("  [")
                    channels_no_unit.append(split_string[0])
                else:
                    split_string = channel.split(" [")
                    channels_no_unit.append(split_string[0])
            
            # Check if the channel is a time channel
            if "Time" not in channels_no_unit:
                channels_no_unit.insert(0, "Time")

        # When a user filter is active and TowerFatigue analysis is enabled,
        # protect the required fatigue load channels from being filtered out.
        # When no filter is active the full timeseries is saved anyway — no action needed.
        if channels_no_unit and self.options["modeling_options"].get("TowerFatigue", {}).get("flag", False):
            for _ch in self._build_qblade_tower_fatigue_required_channels():
                if _ch not in channels_no_unit:
                    channels_no_unit.append(_ch)

        if self.qb_vt['QSim']['DLCGenerator']:
            n_cases = dlc_generator.n_cases
        elif self.qb_vt['QSim']['WNDTYPE'] == 1:
            n_cases = len(self.qb_vt['QTurbSim']['URef'])
        else:
            n_cases = len(self.qb_vt['QSim']['MEANINF'])
            
        case_to_row = self._timeseries_case_row_map(chan_time, n_cases, failed_sim_ids)
        qblade_case_names = tuple(self._qblade_case_name_to_id)
        for case_id, i_ts in sorted(case_to_row.items()):
            timeseries = chan_time[i_ts]
            case_name = qblade_case_names[case_id]
            
            # If filter is provided, filter the timeseries
            if channels_no_unit:
                filtered_timeseries = {}
                # Iterate over each key-value pair in the timeseries
                for key, value in timeseries.items():
                    # Check if the channel is in channels_no_unit
                    if key in channels_no_unit:
                        filtered_timeseries[key] = value  # Add matching channels to filtered_timeseries
                # If filtered_timeseries is not empty, save it
                if filtered_timeseries:
                    output = OpenFASTOutput.from_dict(filtered_timeseries, self.QBLADE_namingOut)
                    output.df.to_pickle(os.path.join(save_dir, case_name + '.p'))
                    if self.options["modeling_options"].get("TowerFatigue", {}).get("flag", False):
                        output.df.to_parquet(os.path.join(save_dir, case_name + '.parquet'), compression="zstd")

            # Only save the original timeseries if no filter is applied
            if not channels_no_unit:
                output = OpenFASTOutput.from_dict(timeseries, self.QBLADE_namingOut)
                output.df.to_pickle(os.path.join(save_dir, case_name + '.p'))
                if self.options["modeling_options"].get("TowerFatigue", {}).get("flag", False):
                    output.df.to_parquet(os.path.join(save_dir, case_name + '.parquet'), compression="zstd")
        
    def read_failure_log(self):
        status_file = os.path.join(self.QBLADE_runDirectory, "qblade_run_failure_log.yaml")
        if os.path.exists(status_file):
            with open(status_file, "r") as f:
                try:
                    return yaml.safe_load(f) or {}
                except yaml.YAMLError:
                    return {}
        return {}

    def get_failed_sim_ids(self):
        failed_sim_ids = []
        failures = self.read_failure_log()
        iteration_key = f"iteration_{self.qb_inumber:03d}"

        if iteration_key in failures and failures[iteration_key].get("failed_simulations"):
            for sim in failures[iteration_key]['failed_simulations']:
                if self._qblade_case_name_to_id:
                    failed_sim_ids.append(self._qblade_case_id(sim))
                else:
                    # Preserve the legacy path when no explicit case registry exists.
                    match = re.search(r'_(\d+)\.sim$', sim)
                    if match:
                        failed_sim_ids.append(int(match.group(1)))

        return failed_sim_ids

    def store_turbines(self):
        # For the moment we only store 1 .*sim file per iteration
        # Make iteration directory
        save_dir = os.path.join(self.QBLADE_runDirectory,'qblade_turbines')
        os.makedirs(save_dir, exist_ok=True)
        
        writer = InputWriter_QBlade()
        writer.qb_vt = self.qb_vt_stored
        writer.QBLADE_runDirectory = save_dir
        writer.QBLADE_namingOut = f"{self.QBLADE_namingOut_stored}_iteration_{self.qb_inumber}"
        writer.store_turbines = True
        writer.execute()
