"""
A basic python script that demonstrates how to use the FST8 reader, writer, and wrapper in a purely
python setting. These functions are constructed to provide a simple interface for controlling FAST
programmatically with minimal additional dependencies.
"""

import os
import shutil
import copy
import json
import platform
import multiprocessing as mp
import time

from openfast_io.FAST_reader import InputReader_OpenFAST
from openfast_io.FAST_writer import InputWriter_OpenFAST
from openfast_io.StC_defaults import default_StC_vt
from weis.aeroelasticse.FAST_wrapper import FAST_wrapper, Turbsim_wrapper, IEC_CoherentGusts
from weis.aeroelasticse.calculated_channels import calculate_channels
from pCrunch.io import OpenFASTOutput, OpenFASTBinary, OpenFASTAscii
from pCrunch import LoadsAnalysis, FatigueParams
from weis.aeroelasticse.openfast_library import FastLibAPI

import numpy as np

_MPI_LAUNCH_REQUEST_TAG = 20
_MPI_LAUNCH_PERMISSION_TAG = 21
_MPI_LAUNCH_COMPLETE_TAG = 22
_MPI_LAUNCH_STARTED_TAG = 23

# Realpath will resolve symlinks when OpenFAST is available on PATH.
_openfast_on_path = shutil.which('openfast')
of_path = os.path.realpath(_openfast_on_path) if _openfast_on_path else 'openfast'
bin_dir  = os.path.dirname(of_path)
lib_dir  = os.path.abspath( os.path.join(os.path.dirname(bin_dir), 'lib') )

mactype = platform.system().lower()
if mactype in ["linux", "linux2"]:
    libext = ".so"
    staticext = ".a"
elif mactype in ["win32", "windows", "cygwin"]: #NOTE: platform.system()='Windows', sys.platform='win32'
    libext = '.dll'
    staticext = ".lib"
elif mactype == "darwin":
    libext = '.dylib'
    staticext = ".a"
else:
    raise ValueError('Unknown platform type: '+mactype)

found = False
for libname in ['libopenfastlib', 'openfastlib']:
    for d in [lib_dir, bin_dir]:
        lib_path = os.path.join(d, libname+libext)
        if os.path.exists(lib_path):
            found = True
            break
    if found:
        break

    
magnitude_channels_default = {
    'LSShftF': ["RotThrust", "LSShftFys", "LSShftFzs"], 
    'LSShftM': ["RotTorq", "LSSTipMys", "LSSTipMzs"],
    'RootMc1': ["RootMxc1", "RootMyc1", "RootMzc1"],
    'RootMc2': ["RootMxc2", "RootMyc2", "RootMzc2"],
    'RootMc3': ["RootMxc3", "RootMyc3", "RootMzc3"],
    'TipDc1': ['TipDxc1', 'TipDyc1', 'TipDzc1'],
    'TipDc2': ['TipDxc2', 'TipDyc2', 'TipDzc2'],
    'TipDc3': ['TipDxc3', 'TipDyc3', 'TipDzc3'],
    'TwrBsM': ['TwrBsMxt', 'TwrBsMyt', 'TwrBsMzt'],
}


class FASTTimeSeries(dict):
    """Dictionary-compatible retained time series carrying its exact FAST case name."""

    def __init__(self, case_name, data):
        super().__init__(data)
        self.case_name = str(case_name)

fatigue_channels_default = {
    'RootMc1': FatigueParams(slope=10),
    'RootMc2': FatigueParams(slope=10),
    'RootMc3': FatigueParams(slope=10),
    'RootMyb1': FatigueParams(slope=10),
    'RootMyb2': FatigueParams(slope=10),
    'RootMyb3': FatigueParams(slope=10),
    'TwrBsM': FatigueParams(slope=4),
    'LSShftM': FatigueParams(slope=4),
}

# channel_extremes_default = [
#     'RotSpeed',
#     'BldPitch1','BldPitch2','BldPitch3',
#     "RotThrust","LSShftFys","LSShftFzs","RotTorq","LSSTipMys","LSSTipMzs","LSShftF","LSShftM",
#     'Azimuth',
#     'TipDxc1', 'TipDxc2', 'TipDxc3',
#     "RootMxc1", "RootMyc1","RootMzc1",
#     "RootMxc2", "RootMyc2","RootMzc2",
#     "RootMxc3", "RootMyc3","RootMzc3",
#     "RootFzb1", "RootFzb2", "RootFzb3",
#     "RootMxb1", "RootMxb2", "RootMxb3",
#     "RootMyb1", "RootMyb2", "RootMyb3",
#     "Spn1FLzb1", "Spn2FLzb1", "Spn3FLzb1", "Spn4FLzb1", "Spn5FLzb1", "Spn6FLzb1", "Spn7FLzb1", "Spn8FLzb1", "Spn9FLzb1",
#     "Spn1MLxb1", "Spn2MLxb1", "Spn3MLxb1", "Spn4MLxb1", "Spn5MLxb1", "Spn6MLxb1", "Spn7MLxb1", "Spn8MLxb1", "Spn9MLxb1",
#     "Spn1MLyb1", "Spn2MLyb1", "Spn3MLyb1", "Spn4MLyb1", "Spn5MLyb1", "Spn6MLyb1", "Spn7MLyb1", "Spn8MLyb1", "Spn9MLyb1",
#     "Spn1FLzb2", "Spn2FLzb2", "Spn3FLzb2", "Spn4FLzb2", "Spn5FLzb2", "Spn6FLzb2", "Spn7FLzb2", "Spn8FLzb2", "Spn9FLzb2",
#     "Spn1MLxb2", "Spn2MLxb2", "Spn3MLxb2", "Spn4MLxb2", "Spn5MLxb2", "Spn6MLxb2", "Spn7MLxb2", "Spn8MLxb2", "Spn9MLxb2",
#     "Spn1MLyb2", "Spn2MLyb2", "Spn3MLyb2", "Spn4MLyb2", "Spn5MLyb2", "Spn6MLyb2", "Spn7MLyb2", "Spn8MLyb2", "Spn9MLyb2",
#     "Spn1FLzb3", "Spn2FLzb3", "Spn3FLzb3", "Spn4FLzb3", "Spn5FLzb3", "Spn6FLzb3", "Spn7FLzb3", "Spn8FLzb3", "Spn9FLzb3",
#     "Spn1MLxb3", "Spn2MLxb3", "Spn3MLxb3", "Spn4MLxb3", "Spn5MLxb3", "Spn6MLxb3", "Spn7MLxb3", "Spn8MLxb3", "Spn9MLxb3",
#     "Spn1MLyb3", "Spn2MLyb3", "Spn3MLyb3", "Spn4MLyb3", "Spn5MLyb3", "Spn6MLyb3", "Spn7MLyb3", "Spn8MLyb3", "Spn9MLyb3",
#     "TwrBsFxt",  "TwrBsFyt", "TwrBsFzt", "TwrBsMxt",  "TwrBsMyt", "TwrBsMzt",
#     "YawBrFxp", "YawBrFyp", "YawBrFzp", "YawBrMxp", "YawBrMyp", "YawBrMzp",
#     "TwHt1FLxt", "TwHt2FLxt", "TwHt3FLxt", "TwHt4FLxt", "TwHt5FLxt", "TwHt6FLxt", "TwHt7FLxt", "TwHt8FLxt", "TwHt9FLxt",
#     "TwHt1FLyt", "TwHt2FLyt", "TwHt3FLyt", "TwHt4FLyt", "TwHt5FLyt", "TwHt6FLyt", "TwHt7FLyt", "TwHt8FLyt", "TwHt9FLyt",
#     "TwHt1FLzt", "TwHt2FLzt", "TwHt3FLzt", "TwHt4FLzt", "TwHt5FLzt", "TwHt6FLzt", "TwHt7FLzt", "TwHt8FLzt", "TwHt9FLzt",
#     "TwHt1MLxt", "TwHt2MLxt", "TwHt3MLxt", "TwHt4MLxt", "TwHt5MLxt", "TwHt6MLxt", "TwHt7MLxt", "TwHt8MLxt", "TwHt9MLxt",
#     "TwHt1MLyt", "TwHt2MLyt", "TwHt3MLyt", "TwHt4MLyt", "TwHt5MLyt", "TwHt6MLyt", "TwHt7MLyt", "TwHt8MLyt", "TwHt9MLyt",
#     "TwHt1MLzt", "TwHt2MLzt", "TwHt3MLzt", "TwHt4MLzt", "TwHt5MLzt", "TwHt6MLzt", "TwHt7MLzt", "TwHt8MLzt", "TwHt9MLzt",
#     "M1N1FMxe", "M4N1FMxe", "M6N1FMxe", "M8N1FMxe", "M10N1FMxe", "M13N1FMxe", "M15N1FMxe", "M17N1FMxe", "M18N2FMxe",
#     "M1N1FMye", "M4N1FMye", "M6N1FMye", "M8N1FMye", "M10N1FMye", "M13N1FMye", "M15N1FMye", "M17N1FMye", "M18N2FMye",
#     "M1N1FMze", "M4N1FMze", "M6N1FMze", "M8N1FMze", "M10N1FMze", "M13N1FMze", "M15N1FMze", "M17N1FMze", "M18N2FMze",
#     "M1N1MMxe", "M4N1MMxe", "M6N1MMxe", "M8N1MMxe", "M10N1MMxe", "M13N1MMxe", "M15N1MMxe", "M17N1MMxe", "M18N2MMxe",
#     "M1N1MMye", "M4N1MMye", "M6N1MMye", "M8N1MMye", "M10N1MMye", "M13N1MMye", "M15N1MMye", "M17N1MMye", "M18N2MMye",
#     "M1N1MMze", "M4N1MMze", "M6N1MMze", "M8N1MMze", "M10N1MMze", "M13N1MMze", "M15N1MMze", "M17N1MMze", "M18N2MMze",
#     ]


class runFAST_pywrapper(object):

    def __init__(self, **kwargs):

        self.FAST_exe           = None
        self.FAST_lib           = None
        self.FAST_InputFile     = None
        self.FAST_directory     = None
        self.FAST_runDirectory  = None
        self.FAST_namingOut     = None
        self.read_yaml          = False
        self.write_yaml         = False
        self.fst_vt             = {}
        self.case               = {}     # dictionary of variable values to change
        self.channels           = {}     # dictionary of output channels to change
        self.keep_time          = False
        self.retained_time_channels = None  # None preserves the complete time histories.
        self.use_exe            = False  # use openfast executable instead of library, helpful for debugging sometimes
        self.goodman            = False
        self.magnitude_channels = magnitude_channels_default
        self.fatigue_channels   = fatigue_channels_default
        self.la                 = None # Will be initialized on first run through
        self.allow_fails        = False
        self.fail_value         = 9999
        self.write_stdout       = False
        self.multiple_loading_files = ''
        self.PEAK_GB            = 0.0
        self.T_INIT             = 0.0
        self.MARGIN_GB          = 0.0
        self.POLL               = 1.0
        self.MAXW              = 0
        self._mpi_launch_parent_rank = None
        
        self.overwrite_outfiles = True   # True: existing output files will be overwritten, False: if output file with the same name already exists, OpenFAST WILL NOT RUN; This is primarily included for code debugging with OpenFAST in the loop or for specific Optimization Workflows where OpenFAST is to be run periodically instead of for every objective function anaylsis

        # Optional population class attributes from key word arguments
        for (k, w) in kwargs.items():
            try:
                setattr(self, k, w)
            except:
                pass

        super(runFAST_pywrapper, self).__init__()

    def init_crunch(self):
        if self.la is None:
            self.la = LoadsAnalysis(
                outputs=[],
                magnitude_channels=self.magnitude_channels,
                fatigue_channels=self.fatigue_channels,
                #extreme_channels=channel_extremes_default,
            )

    def _node_memory_snapshot(self):
        """Read node memory and process RSS without spawning monitoring processes.

        Include all readable processes; the MPI parent selects OpenFAST PIDs and
        library workers. MemAvailable also accounts for non-OpenFAST memory use.
        """
        memory = {}
        with open('/proc/meminfo', encoding='utf-8') as stream:
            for line in stream:
                key, value = line.split(':', 1)
                if key in ('MemTotal', 'MemAvailable'):
                    memory[key] = float(value.split()[0]) / 1024.0 ** 2
        with open('/proc/uptime', encoding='utf-8') as stream:
            uptime = float(stream.read().split()[0])
        ticks = os.sysconf('SC_CLK_TCK')
        page_gb = os.sysconf('SC_PAGE_SIZE') / 1024.0 ** 3
        processes = {}
        executable = os.path.realpath(shutil.which(self.FAST_exe) or self.FAST_exe) if self.FAST_exe else ''
        for pid in os.listdir('/proc'):
            if not pid.isdigit():
                continue
            try:
                with open('/proc/' + pid + '/stat', encoding='utf-8') as stream:
                    fields = stream.read().rsplit(')', 1)[1].split()
                try:
                    exe = os.readlink('/proc/' + pid + '/exe')
                except OSError:
                    exe = ''
                processes[int(pid)] = {
                    'rss': int(fields[21]) * page_gb,
                    'age': uptime - float(fields[19]) / ticks,
                    'openfast': bool(exe) and (exe == executable or os.path.basename(exe).lower() in ('openfast', 'openfast.exe')),
                }
            except (OSError, ValueError, IndexError):
                continue  # A process may exit while /proc is being read.
        return {'total_gb': memory['MemTotal'], 'available_gb': memory['MemAvailable'],
                'processes': processes}

    def _notify_mpi_launch_started(self, pid):
        if self._mpi_launch_parent_rank is not None:
            from openmdao.utils.mpi import MPI
            MPI.COMM_WORLD.send(
                {'case_name': self.FAST_namingOut, 'pid': pid},
                dest=self._mpi_launch_parent_rank, tag=_MPI_LAUNCH_STARTED_TAG)

    def _wait_for_mpi_launch_permission(self):
        if self._mpi_launch_parent_rank is None:
            return

        from openmdao.utils.mpi import MPI

        comm = MPI.COMM_WORLD
        local_rank = int(os.environ.get("SLURM_LOCALID", "0"))
        node = os.environ.get('SLURM_NODEID', platform.node() or 'local')
        request = {
            'case_name': self.FAST_namingOut,
            'node': node,
            'local_rank': local_rank,
            'snapshot': None,
        }
        last_report = 0.0

        while True:
            now = time.monotonic()
            if now - last_report >= self.POLL:
                request['snapshot'] = self._node_memory_snapshot() if self.PEAK_GB > 0 else None
                comm.send(request, dest=self._mpi_launch_parent_rank, tag=_MPI_LAUNCH_REQUEST_TAG)
                last_report = now

            if comm.Iprobe(source=self._mpi_launch_parent_rank, tag=_MPI_LAUNCH_PERMISSION_TAG):
                permission = comm.recv(source=self._mpi_launch_parent_rank, tag=_MPI_LAUNCH_PERMISSION_TAG)
                if permission['case_name'] == self.FAST_namingOut:
                    print(
                        f"OpenFAST launch: case={self.FAST_namingOut}, SLURM_LOCALID={local_rank}, "
                        f"node={node}, mode={permission['mode']}"
                    )
                    return
            time.sleep(min(0.1, self.POLL))

    def _notify_mpi_launch_complete(self):
        if self._mpi_launch_parent_rank is None:
            return

        from openmdao.utils.mpi import MPI

        MPI.COMM_WORLD.send(
            {'case_name': self.FAST_namingOut},
            dest=self._mpi_launch_parent_rank,
            tag=_MPI_LAUNCH_COMPLETE_TAG,
        )
        
    def execute(self):

        if self.multiple_loading_files:
            self.fst_vt = copy.deepcopy(self.fst_vt)
            os.makedirs(self.FAST_runDirectory, exist_ok=True)
            manifest_path = os.path.join(self.multiple_loading_files, 'manifest.json')
            if not os.path.isfile(manifest_path):
                raise FileNotFoundError(f"Missing prescribed-load manifest: {manifest_path}")
            with open(manifest_path, encoding='utf-8') as manifest_file:
                manifest = json.load(manifest_file)
            if self.FAST_namingOut not in manifest:
                raise KeyError(f"No prescribed loads for OpenFAST case {self.FAST_namingOut!r} in {manifest_path}")
            case_loads = manifest[self.FAST_namingOut]
            tower_loads = case_loads.get('tower', [])
            if not isinstance(tower_loads, list) or not tower_loads:
                raise ValueError(f"Case {self.FAST_namingOut!r} has no distributed tower loads in {manifest_path}")

            load_files = [case_loads['aero'], *[entry['file'] for entry in tower_loads]]
            local_load_files = []
            for load_file in load_files:
                source = os.path.join(self.multiple_loading_files, load_file)
                if not os.path.isfile(source):
                    raise FileNotFoundError(f"Missing prescribed-load file for OpenFAST case {self.FAST_namingOut!r}: {source}")
                destination = os.path.join(self.FAST_runDirectory, os.path.basename(source))
                if os.path.abspath(source) != os.path.abspath(destination):
                    shutil.copy2(source, destination)
                local_load_files.append(os.path.basename(destination))

            servodyn = self.fst_vt['ServoDyn']
            if int(servodyn.get('NumNStC', 0)) != 1:
                raise ValueError('OpenFAST.ServoDyn.NumNStC must be 1 when MULTIPLELOADINGFILES is used.')
            if int(servodyn.get('NumTStC', 0)) != len(tower_loads):
                raise ValueError(f"OpenFAST.ServoDyn.NumTStC must be {len(tower_loads)}; received {servodyn.get('NumTStC')!r}.")
            nstc_files = servodyn.get('NStCfiles', [])
            tstc_files = servodyn.get('TStCfiles', [])
            if len(nstc_files) != 1 or len(tstc_files) != len(tower_loads):
                raise ValueError('NStCfiles and TStCfiles must contain NumNStC and NumTStC file names, respectively.')
            servodyn['NStCfiles'] = [name.format(case_name=self.FAST_namingOut) for name in nstc_files]
            servodyn['TStCfiles'] = [name.format(case_name=self.FAST_namingOut) for name in tstc_files]

            wave_file = case_loads.get('wave_elevation')
            if wave_file:
                source = os.path.join(self.multiple_loading_files, wave_file)
                if not os.path.isfile(source):
                    raise FileNotFoundError(
                        f"Missing QBlade wave-elevation file for OpenFAST case {self.FAST_namingOut!r}: {source}"
                    )
                destination = os.path.join(self.FAST_runDirectory, os.path.basename(source))
                if os.path.abspath(source) != os.path.abspath(destination):
                    shutil.copy2(source, destination)
                if os.path.splitext(destination)[1].lower() != '.elev':
                    raise ValueError(f'OpenFAST WaveMod=5 input must have an .Elev extension: {source}')
                wave_dt = float(case_loads['wave_dt'])
                wave_tmax = float(case_loads['wave_tmax'])
                if wave_dt <= 0.0 or wave_tmax <= 0.0:
                    raise ValueError(f'Invalid QBlade wave timing for case {self.FAST_namingOut!r}')
                seastate = self.fst_vt['SeaState']
                seastate['WaveMod'] = 5
                seastate['WaveDT'] = wave_dt
                seastate['WaveTMax'] = wave_tmax
                seastate['WvKinFile'] = os.path.splitext(os.path.basename(destination))[0]
                seastate['WaveStMod'] = int(case_loads['wave_stretching'])
                # Preserve all frequencies in the supplied elevation series and
                # do not add second-order energy that was not in that series.
                seastate['WvLowCOff'] = 0.0
                seastate['WvHiCOff'] = np.pi / wave_dt
                seastate['WvDiffQTF'] = False
                seastate['WvSumQTF'] = False
                # Case-specific DLC values are applied later and normally set
                # WaveMod back to the internally generated spectrum.  Override
                # those values too so the external QBlade realization wins.
                if self.case is not None:
                    self.case[('SeaState', 'WaveMod')] = seastate['WaveMod']
                    self.case[('SeaState', 'WaveDT')] = seastate['WaveDT']
                    self.case[('SeaState', 'WaveTMax')] = seastate['WaveTMax']
                    self.case[('SeaState', 'WvKinFile')] = seastate['WvKinFile']
                    self.case[('SeaState', 'WaveStMod')] = seastate['WaveStMod']
                    self.case[('SeaState', 'WvLowCOff')] = seastate['WvLowCOff']
                    self.case[('SeaState', 'WvHiCOff')] = seastate['WvHiCOff']
                    self.case[('SeaState', 'WvDiffQTF')] = seastate['WvDiffQTF']
                    self.case[('SeaState', 'WvSumQTF')] = seastate['WvSumQTF']

            aero_position = [-abs(float(self.fst_vt['ElastoDyn']['OverHang'])), 0.0, float(self.fst_vt['ElastoDyn']['Twr2Shft'])]
            aero = default_StC_vt()
            aero.update({'StC_DOF_MODE': 4, 'StC_P_X': aero_position[0], 'StC_P_Y': aero_position[1], 'StC_P_Z': aero_position[2], 'PrescribedForcesCoord': 2, 'PrescribedForcesFile': f'"{local_load_files[0]}"'})
            self.fst_vt['NStC'] = [aero]

            self.fst_vt['TStC'] = []
            for entry, load_file in zip(tower_loads, local_load_files[1:]):
                position = entry.get('position', [])
                if len(position) != 3:
                    raise ValueError(f"Tower load entry has invalid StC position: {entry!r}")
                tower = default_StC_vt()
                tower.update({'StC_DOF_MODE': 4, 'StC_P_X': float(position[0]), 'StC_P_Y': float(position[1]), 'StC_P_Z': float(position[2]), 'PrescribedForcesCoord': 2, 'PrescribedForcesFile': f'"{load_file}"'})
                self.fst_vt['TStC'].append(tower)

        # FAST version specific initialization
        reader = InputReader_OpenFAST()
        writer = InputWriter_OpenFAST()

        # Read input model, FAST files or Yaml
        if self.fst_vt == {}:
            reader.FAST_InputFile = self.FAST_InputFile
            reader.FAST_directory = self.FAST_directory
            reader.execute()
        
            # Initialize writer variables with input model
            writer.fst_vt = self.fst_vt = reader.fst_vt
        else:
            writer.fst_vt = self.fst_vt
        writer.FAST_runDirectory = self.FAST_runDirectory
        writer.FAST_namingOut = self.FAST_namingOut
        # Make any case specific variable changes
        if self.case:
            writer.update(fst_update=self.case)
        # Modify any specified output channels
        if self.channels:
            writer.update_outlist(self.channels)
        # Write out FAST model
        writer.execute()
        if self.write_yaml:
            writer.FAST_yamlfile = self.FAST_yamlfile_out
            writer.write_yaml()

        # Make sure pCrunch is ready
        self.init_crunch()
            
        if not self.use_exe: # Use library

            FAST_directory = os.path.split(writer.FAST_InputFileOut)[0]
            
            orig_dir = os.getcwd()
            os.chdir(FAST_directory)
        
            openfastlib = FastLibAPI(self.FAST_lib, os.path.abspath(os.path.basename(writer.FAST_InputFileOut)))
            self._wait_for_mpi_launch_permission()
            try:
                self._notify_mpi_launch_started(os.getpid())
                openfastlib.fast_run()
            finally:
                self._notify_mpi_launch_complete()

            output_dict = {}
            for i, channel in enumerate(openfastlib.output_channel_names):
                output_dict[channel] = openfastlib.output_values[:,i]
            del(openfastlib)
            
            # Add channel to indicate failed run
            output_dict['openfast_failed'] = np.zeros(len(output_dict[channel]))

            # Calculated channels
            calculate_channels(output_dict, self.fst_vt)

            output = OpenFASTOutput.from_dict(output_dict, self.FAST_namingOut, magnitude_channels=self.magnitude_channels)

            # if save_file: write_fast
            os.chdir(orig_dir)

            if not self.keep_time: output_dict = None

        else: # use executable
            wrapper = FAST_wrapper()

            # Run FAST
            wrapper.FAST_exe = self.FAST_exe
            wrapper.FAST_InputFile = os.path.split(writer.FAST_InputFileOut)[1]
            wrapper.FAST_directory = os.path.split(writer.FAST_InputFileOut)[0]

            wrapper.allow_fails = self.allow_fails
            wrapper.fail_value  = self.fail_value
            wrapper.write_stdout = self.write_stdout
            wrapper.on_started = self._notify_mpi_launch_started

            FAST_Output     = os.path.join(wrapper.FAST_directory, wrapper.FAST_InputFile[:-3]+'outb')
            FAST_Output_txt = os.path.join(wrapper.FAST_directory, wrapper.FAST_InputFile[:-3]+'out')

            #check if OpenFAST is set not to overwrite existing output files, TODO: move this further up in the workflow for minor computation savings
            if self.overwrite_outfiles or (not self.overwrite_outfiles and not (os.path.exists(FAST_Output) or os.path.exists(FAST_Output_txt))):
                self._wait_for_mpi_launch_permission()
                try:
                    failed = wrapper.execute()
                finally:
                    self._notify_mpi_launch_complete()
                if failed:
                    print('OpenFAST Failed! Please check the run logs.')
                    if self.allow_fails:
                        print(f'OpenFAST failures are allowed. All outputs set to {self.fail_value}')
                    else:
                        raise Exception('OpenFAST Failed! Please check the run logs.')
            else:
                failed = False
                print('OpenFAST not executed: Output file "%s" already exists. To overwrite this output file, set "overwrite_outfiles = True".'%FAST_Output)

            if not failed:
                if os.path.exists(FAST_Output):
                    output_init = OpenFASTBinary(FAST_Output, magnitude_channels=self.magnitude_channels)
                elif os.path.exists(FAST_Output_txt):
                    output_init = OpenFASTAscii(FAST_Output_txt, magnitude_channels=self.magnitude_channels)
                    
                output_init.read()

                # Make output dict
                output_dict = {}
                for i, channel in enumerate(output_init.channels):
                    output_dict[channel] = output_init.df[channel].to_numpy()

                # Add channel to indicate failed run
                output_dict['openfast_failed'] = np.zeros(len(output_dict[channel]))

                # Calculated channels
                calculate_channels(output_dict, self.fst_vt)

                # Re-make output
                output = OpenFASTOutput.from_dict(output_dict, self.FAST_namingOut)
            
            else: # fill with -9999s
                output_dict = {}
                output_dict['Time'] = np.arange(self.fst_vt['Fst']['TStart'],self.fst_vt['Fst']['TMax'],self.fst_vt['Fst']['DT'])
                for module in self.fst_vt['outlist']:
                    for channel in self.fst_vt['outlist'][module]:
                        if self.fst_vt['outlist'][module][channel]:
                            output_dict[channel] = np.full(len(output_dict['Time']), fill_value=self.fail_value, dtype=float)

                # Add channel to indicate failed run
                output_dict['openfast_failed'] = np.ones(len(output_dict['Time']), dtype=np.uint8)

                output = OpenFASTOutput.from_dict(output_dict, self.FAST_namingOut, magnitude_channels=self.magnitude_channels)

            # clear dictionary if we're not keeping time
            if not self.keep_time: output_dict = None



        # Trim Data
        if self.fst_vt['Fst']['TStart'] > 0.0:
            output.trim_data(tmin=self.fst_vt['Fst']['TStart'], tmax=self.fst_vt['Fst']['TMax'])
        case_name, sum_stats, extremes, dels, damage = self.la._process_output(output,
                                                                               return_damage=True,
                                                                               goodman_correction=self.goodman)

        if str(case_name) != str(self.FAST_namingOut):
            raise RuntimeError(
                f"OpenFAST result identity mismatch: expected {self.FAST_namingOut!r}, got {case_name!r}."
            )
        output_dict = self._retain_time_series(output_dict)
        return case_name, sum_stats, extremes, dels, damage, output_dict

    def _retain_time_series(self, output_dict):
        """Reduce only the returned histories, after all per-case processing."""
        if output_dict is None:
            return None
        if self.retained_time_channels is not None:
            missing = [channel for channel in self.retained_time_channels if channel not in output_dict]
            if missing:
                raise KeyError(
                    f"OpenFAST case {self.FAST_namingOut!r} is missing required retained channels: {missing}"
                )
            # Columns can be views into the entire decoded output matrix. Own
            # each retained array so the omitted channels can actually be freed.
            output_dict = {
                channel: np.array(output_dict[channel], copy=True, order='C')
                for channel in self.retained_time_channels
            }
        return FASTTimeSeries(self.FAST_namingOut, output_dict)


class runFAST_pywrapper_batch(object):

    def __init__(self):
        self.FAST_exe           = of_path   # Path to executable
        self.FAST_lib           = lib_path
        self.FAST_InputFile     = None
        self.FAST_directory     = None
        self.FAST_runDirectory  = None

        self.read_yaml          = False
        self.FAST_yamlfile_in   = ''
        self.fst_vt             = {}
        self.write_yaml         = False
        self.FAST_yamlfile_out  = ''

        self.case_list          = []
        self.case_name_list     = []
        self.channels           = {}

        self.overwrite_outfiles = True
        self.keep_time          = False
        self.retained_time_channels = None

        self.goodman            = False
        self.magnitude_channels = magnitude_channels_default
        self.fatigue_channels   = fatigue_channels_default
        self.la                 = None
        self.use_exe            = False
        self.allow_fails        = False
        self.fail_value         = 9999
        self.write_stdout       = False
        self.multiple_loading_files = ''
        self.nFD                = 1
        self.PEAK_GB            = 0.0
        self.T_INIT             = 0.0
        self.MARGIN_GB          = 0.0
        self.POLL               = 1.0
        self.MAXW              = 0
        
        self.post               = None

    def init_crunch(self):
        if self.la is None:
            self.la = LoadsAnalysis(
                outputs=[],
                magnitude_channels=self.magnitude_channels,
                fatigue_channels=self.fatigue_channels,
                #extreme_channels=channel_extremes_default,
            )

    def create_case_data(self):

        case_data_all = []
        for i in range(len(self.case_list)):
            case_data = {}
            case_data['case']               = self.case_list[i]
            case_data['case_name']          = self.case_name_list[i]
            case_data['FAST_exe']           = self.FAST_exe
            case_data['FAST_lib']           = self.FAST_lib
            case_data['FAST_runDirectory']  = self.FAST_runDirectory
            case_data['FAST_InputFile']     = self.FAST_InputFile
            case_data['FAST_directory']     = self.FAST_directory
            case_data['read_yaml']          = self.read_yaml
            case_data['FAST_yamlfile_in']   = self.FAST_yamlfile_in
            case_data['fst_vt']             = self.fst_vt
            case_data['write_yaml']         = self.write_yaml
            case_data['FAST_yamlfile_out']  = self.FAST_yamlfile_out
            case_data['channels']           = self.channels
            case_data['overwrite_outfiles'] = self.overwrite_outfiles
            case_data['use_exe']            = self.use_exe
            case_data['allow_fails']        = self.allow_fails
            case_data['fail_value']         = self.fail_value
            case_data['write_stdout']       = self.write_stdout
            for key in ('PEAK_GB', 'T_INIT', 'MARGIN_GB', 'POLL', 'MAXW'):
                case_data[key] = getattr(self, key)
            case_data['multiple_loading_files'] = self.multiple_loading_files
            case_data['keep_time']          = self.keep_time
            case_data['retained_time_channels'] = self.retained_time_channels
            case_data['goodman']            = self.goodman
            case_data['magnitude_channels'] = self.magnitude_channels
            case_data['fatigue_channels']   = self.fatigue_channels
            case_data['post']               = self.post

            case_data_all.append(case_data)

        return case_data_all
    
    def run_serial(self):
        # Run batch serially
        if not os.path.exists(self.FAST_runDirectory):
            os.makedirs(self.FAST_runDirectory)

        self.init_crunch()
            
        case_data_all = self.create_case_data()
            
        ss = {}
        et = {}
        dl = {}
        dam = {}
        ct = []
        for c in case_data_all:
            _name, _ss, _et, _dl, _dam, _ct = evaluate(c)
            ss[_name] = _ss
            et[_name] = _et
            dl[_name] = _dl
            dam[_name] = _dam
            ct.append(_ct)
            
        summary_stats, extreme_table, DELs, Damage = self.la.post_process(ss, et, dl, dam)

        return summary_stats, extreme_table, DELs, Damage, ct

    def run_multi(self, cores=None):
        # Run cases in parallel, threaded with multiprocessing module

        if not os.path.exists(self.FAST_runDirectory):
            os.makedirs(self.FAST_runDirectory)

        if not cores:
            cores = mp.cpu_count()
        pool = mp.Pool(cores)

        self.init_crunch()

        case_data_all = self.create_case_data()

        output = pool.map(evaluate_multi, case_data_all)
        pool.close()
        pool.join()

        ss = {}
        et = {}
        dl = {}
        dam = {}
        ct = []
        for _name, _ss, _et, _dl, _dam, _ct in output:
            ss[_name] = _ss
            et[_name] = _et
            dl[_name] = _dl
            dam[_name] = _dam
            ct.append(_ct)
            
        summary_stats, extreme_table, DELs, Damage = self.la.post_process(ss, et, dl, dam)

        return summary_stats, extreme_table, DELs, Damage, ct

    def _memory_allows_launch(self, snapshot, active, now):
        processes = snapshot['processes']
        tracked = {run['pid']: run for run in active.values()}
        # Wait for a fresh observation of every newly started process.
        if any(pid not in processes for pid in tracked):
            return False
        selected = {pid: proc for pid, proc in processes.items()
                    if proc['openfast'] or pid in tracked}
        if self.MAXW > 0 and len(selected) >= self.MAXW:
            return False
        committed = snapshot['total_gb'] - snapshot['available_gb']
        for pid, proc in selected.items():
            age = now - tracked[pid]['start'] if pid in tracked else proc['age']
            if age < self.T_INIT:
                committed += max(0.0, self.PEAK_GB - proc['rss'])
        if (committed + self.PEAK_GB > snapshot['total_gb'] - self.MARGIN_GB
                or snapshot['available_gb'] < self.PEAK_GB):
            return False
        return True

    def run_mpi(self, mpi_comm_map_down):

        # Run in parallel with mpi
        from openmdao.utils.mpi import MPI

        # mpi comm management
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        sub_ranks = mpi_comm_map_down[rank]
        size = len(sub_ranks)

        N_cases = len(self.case_list)
        N_loops = int(np.ceil(float(N_cases)/float(size)))
        
        # file management
        if not os.path.exists(self.FAST_runDirectory) and rank == 0:
            os.makedirs(self.FAST_runDirectory)

        self.init_crunch()

        case_data_all = self.create_case_data()

        launch_control_requested = any(
            value > 0 for value in (self.PEAK_GB, self.MAXW)
        )
        launch_control = self.nFD == 1 and launch_control_requested
        if launch_control_requested and self.nFD != 1:
            print(f"OpenFAST launch control disabled because nFD={self.nFD}; existing MPI scheduling is unchanged.")
        node_state = {}
        active_ranks = {}
        if launch_control and self.POLL <= 0:
            raise ValueError('OpenFAST POLL must be greater than zero.')
        if launch_control and self.PEAK_GB > 0 and platform.system() != 'Linux':
            raise ValueError('Dynamic OpenFAST memory control requires Linux /proc.')

        output = []
        for i in range(N_loops):
            idx_s    = i*size
            idx_e    = min((i+1)*size, N_cases)

            for j, case_data in enumerate(case_data_all[idx_s:idx_e]):
                if launch_control:
                    case_data['_mpi_launch_parent_rank'] = rank
                data   = [evaluate_multi, case_data]
                rank_j = sub_ranks[j]
                comm.send(data, dest=rank_j, tag=0)

            batch_ranks = sub_ranks[:idx_e - idx_s]
            if not launch_control:
                for rank_j in batch_ranks:
                    output.append(comm.recv(source=rank_j, tag=1))
                continue

            remaining = set(batch_ranks)
            expected_cases = {
                rank_j: case_data['case_name']
                for rank_j, case_data in zip(batch_ranks, case_data_all[idx_s:idx_e])
            }
            waiting = {}
            batch_results = {}

            while remaining:
                progressed = False

                status = MPI.Status()
                while comm.Iprobe(source=MPI.ANY_SOURCE, tag=_MPI_LAUNCH_REQUEST_TAG, status=status):
                    source = status.Get_source()
                    request = comm.recv(source=source, tag=_MPI_LAUNCH_REQUEST_TAG)
                    if (
                        source in remaining
                        and source not in active_ranks
                        and request['case_name'] == expected_cases[source]
                    ):
                        waiting[source] = request
                    progressed = True

                status = MPI.Status()
                while comm.Iprobe(source=MPI.ANY_SOURCE, tag=_MPI_LAUNCH_COMPLETE_TAG, status=status):
                    source = status.Get_source()
                    completed = comm.recv(source=source, tag=_MPI_LAUNCH_COMPLETE_TAG)
                    if source in active_ranks and completed['case_name'] == expected_cases[source]:
                        node = active_ranks.pop(source)
                        node_state[node]['active'].pop(source, None)
                        if node_state[node]['pending'] == source:
                            node_state[node]['pending'] = None
                    progressed = True

                status = MPI.Status()
                while comm.Iprobe(source=MPI.ANY_SOURCE, tag=1, status=status):
                    source = status.Get_source()
                    result = comm.recv(source=source, tag=1)
                    if source in remaining:
                        batch_results[source] = result
                        remaining.remove(source)
                        waiting.pop(source, None)
                        node = active_ranks.pop(source, None)
                        if node is not None:
                            node_state[node]['active'].pop(source, None)
                            if node_state[node]['pending'] == source:
                                node_state[node]['pending'] = None
                    progressed = True

                status = MPI.Status()
                while comm.Iprobe(source=MPI.ANY_SOURCE, tag=_MPI_LAUNCH_STARTED_TAG, status=status):
                    source = status.Get_source()
                    started = comm.recv(source=source, tag=_MPI_LAUNCH_STARTED_TAG)
                    if source in active_ranks and started['case_name'] == expected_cases[source]:
                        state = node_state[active_ranks[source]]
                        # Popen has returned an actual child PID (or the library worker).
                        state['active'][source] = {'pid': started['pid'], 'start': time.monotonic()}
                        if state['pending'] == source:
                            state['pending'] = None
                    progressed = True

                now = time.monotonic()
                for source, request in list(waiting.items()):
                    if source not in waiting:
                        continue
                    node = request['node']
                    state = node_state.setdefault(node, {'active': {}, 'pending': None, 'last_check': 0.0})
                    if state['pending'] is not None or now - state['last_check'] < self.POLL:
                        continue
                    state['last_check'] = now
                    if self.MAXW > 0 and len(state['active']) >= self.MAXW:
                        continue
                    if self.PEAK_GB > 0:
                        if not self._memory_allows_launch(request['snapshot'], state['active'], now):
                            continue
                    comm.send(
                        {'case_name': request['case_name'], 'mode': 'dynamic'},
                        dest=source, tag=_MPI_LAUNCH_PERMISSION_TAG)
                    state['active'][source] = {'pid': None, 'start': now}
                    state['pending'] = source
                    active_ranks[source] = node
                    # Require new node measurements before authorizing another case.
                    for waiting_source in list(waiting):
                        if waiting[waiting_source]['node'] == node:
                            del waiting[waiting_source]
                    progressed = True

                if not progressed:
                    time.sleep(0.05)

            output.extend(batch_results[rank_j] for rank_j in batch_ranks)

        ss = {}
        et = {}
        dl = {}
        dam = {}
        ct = []
        for _name, _ss, _et, _dl, _dam, _ct in output:
            ss[_name] = _ss
            et[_name] = _et
            dl[_name] = _dl
            dam[_name] = _dam
            ct.append(_ct)

        summary_stats, extreme_table, DELs, Damage = self.la.post_process(ss, et, dl, dam)
        
        return summary_stats, extreme_table, DELs, Damage, ct



def evaluate(indict):
    # Batch FAST pyWrapper call, as a function outside the runFAST_pywrapper_batch class for pickle-ablility

    # Could probably do this with vars(fast), but this gives tighter control
    known_keys = ['case', 'case_name', 'FAST_exe', 'FAST_lib', 'FAST_runDirectory',
                  'FAST_InputFile', 'FAST_directory', 'read_yaml', 'FAST_yamlfile_in', 'fst_vt',
                  'write_yaml', 'FAST_yamlfile_out', 'channels', 'overwrite_outfiles', 'keep_time',
                  'goodman','magnitude_channels','fatigue_channels','post','use_exe','allow_fails','fail_value', 'write_stdout',
                  'multiple_loading_files', 'PEAK_GB', 'T_INIT', 'MARGIN_GB', 'POLL', 'MAXW',
                  '_mpi_launch_parent_rank', 'retained_time_channels']
    
    fast = runFAST_pywrapper()
    for k in indict:
        if k == 'case_name':
            fast.FAST_namingOut = indict['case_name']
        elif k in known_keys:
            setattr(fast, k, indict[k])
        else:
            print(f'WARNING: Unknown OpenFAST executation parameter, {k}')
    
    return fast.execute()

def evaluate_multi(indict):
    # helper function for running with multiprocessing.Pool.map
    # converts list of arguement values to arguments
    return evaluate(indict)
