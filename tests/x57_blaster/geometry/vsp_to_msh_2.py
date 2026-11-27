import openvsp as vsp
import numpy as np
from scipy.interpolate import PchipInterpolator

from sdpm.gmsh import MeshLoader
import sdpm
# import funtofem


#OPENVSP API IN THE ENV

cfg1 = {
    'vspfile': '/home/jerome/lab/softwares/aeroprop/tests/x57_blaster/geometry/rectangularwingwithhighliftpropeller.vsp3',
    'compNames': {'wing': 'Wing'},
    'nchord': 300,
    'nspan': 20,
    'span_cluster': 0.6,
    'meshtype': 'surface',
    'isSym': 0
}
cfgdefault = {
    'vspfile': '/home/jerome/lab/softwares/AeroStructure/default_wing/test.vsp3',
    'compNames': {'wing': 'Wing'},
    'nchord': 10,
    'nspan': 5,
    'meshtype': 'surface',
    'isSym': 1
}
cfg_pazy = {
    'vspfile': '/mnt/c/Users/jerom/Documents/Softwares/AeroStructure/Pazy/Pazy.vsp3',
    'compNames': {'wing': 'Wing'},
    'nchord': 40,
    'nspan': 20,
    'meshtype': 'surface',
    'isSym': 1
}

class MeshAeroBuilder():
    def __init__(self, **cfg):
        """Builder class for surface mesh generation
        """
        vspfile = cfg.get('vspfile')
        compNames = cfg.get('compNames')
        span_cluster = cfg.get('span_cluster', 0.5)
        nchord = cfg.pop('nchord', 50)
        nspan = cfg.pop('nspan', 10)
        meshtype = cfg.pop('meshtype', 'surface')
        isSym = cfg.pop('isSym', 0)
        if meshtype == 'surface':  # Possible options 'surface', 'volume'
            gmsh_filename = '/home/jerome/lab/softwares/aeroprop/tests/x57_blaster/geometry/rectangularwingwithhighliftpropeller.msh'
            # gmsh_filename = '/home/jerome/lab/softwares/AeroStructure/oas_tacs_wing/grad_verif.msh'
            #gmsh_filename = '/mnt/c/Users/jerom/Documents/Softwares/AeroStructure/Pazy/surface_mesh.msh'
            self.generate_gmshFile(vspfile, gmsh_filename, compNames, nchord, nspan, half_wing=isSym, span_cluster=span_cluster)
        elif meshtype == 'volume':
            # TODO: Implement volume mesh generation
            # Retreive wing sections and use gmshCFD
            raise NotImplementedError(
                "Volume mesh generation is not implemented.")

        self.initialize(gmsh_filename)

    def initialize(self, gmsh_filename):
        sdpmMesh = MeshLoader(gmsh_filename).run()
        # raise NotImplementedError(
        #     "The initialize method must be implemented in a subclass.")

    def get_mesh(self):
        raise NotImplementedError(
            "The get_mesh method must be implemented in a subclass.")

    def get_options(self):
        raise NotImplementedError(
            "The get_options method must be implemented in a subclass.")

    def generate_gmshFile(self, vspfile, gmshfile, compNames, nchord=None, nspan=None, half_wing=True, span_cluster=0.5):
        """Create a gmsh mesh file of the wing in the vsp CAD
        """
        import openvsp.degen_geom_parse as dg_parse
        import os

        compName = compNames['wing']

        path = os.path.dirname(vspfile)
        degenGeom_file = f"{path}/{compName}_degen.csv" if path != '' else f"{compName}_degen.csv"

        vsp.ClearVSPModel()
        vsp.ReadVSPFile(vspfile)
        comp_id = vsp.FindGeom(compName, 0)  # Find component
        if comp_id == '':
            raise RuntimeError(
                f"Unable to find geometry '{compName}' in VSP file.")

        # Modify number of panels
        vsp.SetParmVal(comp_id, 'Tess_W', 'Shape', nchord)

        # vsp.SetParmVal(comp_id, 'Tess_W', 'Shape', nchord)
        # vsp.SetParmVal(comp_id, 'LECluster', 'WingGeom', 1.0)
        # vsp.SetParmVal(comp_id, 'TECluster', 'WingGeom', 1.0)
        # vsp.SetParmVal(comp_id, 'RootCluster', 'WingGeom', 1.0)
        # vsp.SetParmVal(comp_id, 'TipCluster', 'WingGeom', 1.0)

        nsection = vsp.GetNumXSec(vsp.GetXSecSurf(comp_id, 0))

        if not half_wing:
            nspan = (nspan+1)//2

        # Spanwise panels
        # If nspan is uneven, this will floor the number of panels
        spanTot = vsp.GetParmVal(comp_id, 'TotalSpan', 'WingGeom') / 2
        for isec in range(nsection):
            xsec = vsp.GetXSecSurf(comp_id, isec)
            spanSec = vsp.GetParmVal(comp_id, 'Span', f'XSec_{isec}')
            npanels = int(nspan * spanSec/spanTot)
            vsp.SetParmVal(comp_id, 'SectTess_U', f'XSec_{isec}', npanels+1)
        vsp.SetParmVal(comp_id, 'Tess_U', 'Shape', nspan)

        # Create set with wing
        set_idx = 10  # Can be anything but 0, 1, 2, 3
        set_id = vsp.SetSetFlag(comp_id, set_idx, True)

        # Run DegenGeom computation
        vsp.SetComputationFileName(vsp.DEGEN_GEOM_CSV_TYPE, degenGeom_file)
        vsp.SetComputationFileName(vsp.DEGEN_GEOM_M_TYPE, degenGeom_file)
        vsp.ComputeDegenGeom(set_idx, vsp.DEGEN_GEOM_CSV_TYPE)
        if not os.path.exists(degenGeom_file):
            print(
                f"--dump_gmsh::Error: The file {degenGeom_file} was not generated.")
            return -1

        # # Find a parse results
        # res_id = vsp.FindResultsID("DegenGeom", 0)
        # parsed = dg_parse.parse_degen_geom(res_id)

        # # Check if the parsed data is empty
        # if not parsed:
        #     raise RuntimeError(
        #         "No parsed data found in the DegenGeom results.")

        res_id = vsp.FindLatestResultsID("DegenGeom")
        if not res_id or res_id == "Default":
            raise RuntimeError(f"DegenGeom results invalid: '{res_id}'")

        # Debug utile : voir ce que contient vraiment le Results object
        vsp.PrintResults(res_id)
        parsed = dg_parse.parse_degen_geom(res_id)
        # Extract exact number of points
        nChord = 0
        nSpan = 0
        for pp in parsed:
            nChord += len(pp.surf.x[0])
            nSpan += len(pp.surf.x)

        # Extract coordinates
        xyz = [np.zeros((len(pp.surf.x[0]), len(pp.surf.x), 3))
               for pp in parsed]
        for ipp, pp in enumerate(parsed):
            nc = len(pp.surf.x[0])
            ns = len(pp.surf.x)
            for isec in range(ns):
                for j in range(nc):
                    xyz[ipp][j, isec, 0] = pp.surf.x[isec][j]
                    xyz[ipp][j, isec, 1] = pp.surf.y[isec][j]
                    xyz[ipp][j, isec, 2] = pp.surf.z[isec][j]

        if half_wing:
            xyz = xyz[0]
        else:
            xyz[1] = np.delete(xyz[1], 0, axis=1)
            xyz[1] = np.flip(xyz[1], axis=1)
            xyz = np.concatenate((xyz[1], xyz[0]), axis=1)

        # Refine spanwise spacing near the wingtips.
        y_original = np.mean(xyz[:, :, 1], axis=0)

        idx = np.argsort(y_original)
        y_original = y_original[idx]
        xyz = xyz[:, idx, :]

        if np.any(np.diff(y_original) <= 1e-10):
            raise ValueError('Invalid spanwise stations.')

        nspan_target = 2 * nspan if not half_wing else nspan

        s = np.linspace(0.0, 1.0, nspan_target + 1)
        s_uniform = s
        s_cosine = 0.5 * (1.0 - np.cos(np.pi * s))

        s_new = (1.0 - span_cluster) * s_uniform + span_cluster * s_cosine
        y_new = y_original[0] + (y_original[-1] - y_original[0]) * s_new

        xyz = PchipInterpolator(y_original, xyz, axis=1)(y_new)
        xyz[:, :, 1] = y_new[None, :]

        print('Spanwise stations:', len(y_new))
        print('Minimum spanwise spacing:', np.min(np.diff(y_new)))
        print('Maximum spanwise spacing:', np.max(np.diff(y_new)))


        # Preserve the complete TE -> LE -> TE contour for resampling.
        # Both sides must reach the same TE point before removing its duplicate.
        xyz_original = xyz.copy()
        xyz = sharpen_te(xyz)
        # xyz = sdpmflut_chordwise(xyz)
        xyz = gaussian_chordwise(xyz)

        # Confirm the sharpened endpoints coincide across the whole span.
        te_gap = np.linalg.norm(xyz[0, :, :] - xyz[-1, :, :], axis=1)
        if np.max(te_gap) > 1e-10:
            raise ValueError(f'Trailing edge is not closed: max gap = {np.max(te_gap):.3e} m')

        # Remove exactly ONE duplicated endpoint after resampling both surfaces.
        xyz = xyz[:-1, :, :]

        j = xyz.shape[1] // 2

        te = xyz[0, j, :]
        upper = xyz[1, j, :]
        lower = xyz[-1, j, :]

        print('\n--- Trailing-edge mesh diagnostics ---')
        print('TE:', te)
        print('Upper adjacent node:', upper)
        print('Lower adjacent node:', lower)

        print('Upper dx:', abs(te[0] - upper[0]))
        print('Lower dx:', abs(te[0] - lower[0]))

        print('Upper dz:', abs(te[2] - upper[2]))
        print('Lower dz:', abs(te[2] - lower[2]))

        print('Number of chordwise nodes:', xyz.shape[0])

        import matplotlib.pyplot as plt

        j = xyz.shape[1] // 2

        plt.figure(figsize=(12, 5))

        plt.plot(xyz_original[:, j, 0], xyz_original[:, j, 2], 'ko-', markersize=3, linewidth=0.8, label='Original OpenVSP')
        plt.plot(xyz[:, j, 0], xyz[:, j, 2], 'r.--', markersize=3, linewidth=0.8, label='Redistributed mesh')

        plt.xlabel('x [m]')
        plt.ylabel('z [m]')
        plt.title('Airfoil geometry comparison at midspan')
        plt.axis('equal')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()


        # xyz = xyz_original[:-1,:,:]

        # Get the number of points along span and chord
        nChord = xyz.shape[0]  # Number of chordwise points
        nSpan = xyz.shape[1]   # Number of spanwise points

        # Prepare for GMSH
        nodes = []
        elements = []
        node_id = 1
        node_map = {}  # Map (span_index, chord_index) to node_id

        for isec in range(nSpan):
            for j in range(nChord):
                nodes.append(
                    f"{node_id} {xyz[j, isec, 0]} {xyz[j, isec, 1]} {xyz[j, isec, 2]}")
                node_map[(isec, j)] = node_id
                node_id += 1

        # Create line elements from spanwise nodes on the trailing edge
        element_id = 1
        for isec in range(nSpan - 1):
            n1 = node_map[(isec, 0)]
            n2 = node_map[(isec + 1, 0)]
            elements.append(f"{element_id} 1 2 1 11 {n1} {n2}")
            element_id += 1

        # Quad elements
        for isec in range(nSpan - 1):
            for j in range(nChord - 1):
                n1 = node_map[(isec, j)]         # Bottom-left
                n2 = node_map[(isec, j + 1)]     # Bottom-right
                n3 = node_map[(isec + 1, j + 1)]  # Top-right
                n4 = node_map[(isec + 1, j)]     # Top-left
                elements.append(f"{element_id} 3 2 2 2 {n1} {n2} {n3} {n4}")
                element_id += 1
            # Add last quad element for the last chordwise node
            n1 = node_map[(isec, nChord - 1)]
            n2 = node_map[(isec, 0)]
            n3 = node_map[(isec + 1, 0)]
            n4 = node_map[(isec + 1, nChord - 1)]
            elements.append(f"{element_id} 3 2 2 2 {n1} {n2} {n3} {n4}")
            element_id += 1

        # Write the GMSH MSH file (version 2 format)
        with open(gmshfile, 'w') as f:
            f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
            f.write(
                f"$PhysicalNames\n2\n1 1 \"wTe\"\n2 2 \"{compNames['wing']}\"\n$EndPhysicalNames\n")
            f.write("$Nodes\n")
            f.write(f"{len(nodes)}\n")
            for node in nodes:
                f.write(node + "\n")
            f.write("$EndNodes\n")
            f.write("$Elements\n")
            f.write(f"{len(elements)}\n")
            for element in elements:
                f.write(element + "\n")
            f.write("$EndElements\n")
        if not os.path.exists(gmshfile):
            print(
                f"--generate_gmshFile::Error: The file {gmshfile} was not generated.")
            return -1
        print(
            f'--generate_gmshFile::Info: GMSH file "{gmshfile}" generated successfully.')
        return 0

    def get_xyz(self, vspfile, compNames, nchord=None, nspan=None, half_wing=False):
        import openvsp.degen_geom_parse as dg_parse
        import os

        compName = compNames['wing']

        path = os.path.dirname(vspfile)
        degenGeom_file = f"{path}/{compName}_degen.csv" if path != '' else f"{compName}_degen.csv"

        vsp.ClearVSPModel()
        vsp.ReadVSPFile(vspfile)
        comp_id = vsp.FindGeom(compName, 0)  # Find component
        if comp_id == '':
            raise RuntimeError(
                f"Unable to find geometry '{compName}' in VSP file.")

        # Modify number of panels
        vsp.SetParmVal(comp_id, 'Tess_W', 'Shape', nchord)
        nsection = vsp.GetNumXSec(vsp.GetXSecSurf(comp_id, 0))

        if not half_wing:
            nspan = (nspan+1)//2

        # Spanwise panels
        # If nspan is uneven, this will floor the number of panels
        spanTot = vsp.GetParmVal(comp_id, 'TotalSpan', 'WingGeom') / 2
        for isec in range(nsection):
            xsec = vsp.GetXSecSurf(comp_id, isec)
            spanSec = vsp.GetParmVal(comp_id, 'Span', f'XSec_{isec}')
            npanels = int(nspan * spanSec/spanTot)
            vsp.SetParmVal(comp_id, 'SectTess_U', f'XSec_{isec}', npanels+1)
        vsp.SetParmVal(comp_id, 'Tess_U', 'Shape', nspan)

        # Create set with wing
        set_idx = 10  # Can be anything but 0, 1, 2, 3
        set_id = vsp.SetSetFlag(comp_id, set_idx, True)

        # Run DegenGeom computation
        vsp.SetComputationFileName(vsp.DEGEN_GEOM_CSV_TYPE, degenGeom_file)
        vsp.SetComputationFileName(vsp.DEGEN_GEOM_M_TYPE, degenGeom_file)
        vsp.ComputeDegenGeom(set_idx, vsp.DEGEN_GEOM_CSV_TYPE)
        if not os.path.exists(degenGeom_file):
            print(
                f"--dump_gmsh::Error: The file {degenGeom_file} was not generated.")
            return -1

        # Find a parse results
        res_id = vsp.FindResultsID("DegenGeom", 0)
        parsed = dg_parse.parse_degen_geom(res_id)

        # Check if the parsed data is empty
        if not parsed:
            raise RuntimeError(
                "No parsed data found in the DegenGeom results.")

        # Extract exact number of points
        nChord = 0
        nSpan = 0
        for pp in parsed:
            nChord += len(pp.surf.x[0])
            nSpan += len(pp.surf.x)

        # Extract coordinates
        xyz = [np.zeros((len(pp.surf.x[0]), len(pp.surf.x), 3))
               for pp in parsed]
        for ipp, pp in enumerate(parsed):
            nc = len(pp.surf.x[0])
            ns = len(pp.surf.x)
            for isec in range(ns):
                for j in range(nc):
                    xyz[ipp][j, isec, 0] = pp.surf.x[isec][j]
                    xyz[ipp][j, isec, 1] = pp.surf.y[isec][j]
                    xyz[ipp][j, isec, 2] = pp.surf.z[isec][j]
        if half_wing:
            xyz = xyz[0]
        else:
            # Remove first spanwise section in xyz[1]
            xyz[1] = np.delete(xyz[1], 0, axis=1)
            xyz[1] = np.flip(xyz[1], axis=1)
            xyz = np.concatenate((xyz[1], xyz[0]), axis=1)
        return xyz
    

class AeroSdpm_Wing_Builder(MeshAeroBuilder):
    def initialize(self, gmshfile, compNames, teNames):
        self.compNames = compNames
        sdpmMesh = MeshLoader(gmshfile).run()
        sdpmProblem = sdpm.Problem(sdpmMesh)
        sdpmBodies = {}
        for i, (componentName, bodyName) in enumerate(self.compNames.items()):
            if componentName == 'wing' or componentName == 'tail':
                body = sdpm.Body(sdpmMesh, bodyName, teNames[i], 1.)
                sdpmBodies[componentName] = body
                sdpmProblem.addBody(body)
        sdpmProblem.setGeometry(1., 1., 0., 0., 0., self.isSym())
        sdpmProblem.setFreestream(0., 0., 0.)
        sdpmSolver = sdpm.Solver(sdpmProblem, vrb=0)
        # sdpmAdj = sdpm.AdjointSteady(sdpmSolver)
        self._sdpm = {'msh': sdpmMesh, 'pbl': sdpmProblem, 'bdies': sdpmBodies,
                      'sol': sdpmSolver} #, 'adj': sdpmAdj}

    def isSym(self):
        return True

    def get_mesh(self):
        xaero0 = {}
        for ibdy, (bodyName, body) in enumerate(self._sdpm['bdies'].items()):
            nods = body.getNodes()
            xyz = np.zeros((len(nods), 3))
            for i in range(len(nods)):
                coords = nods[i].getCoords()
                for j in range(3):
                    xyz[i, j] = coords[j]
            xaero0[bodyName] = xyz
        return xaero0

    def get_options(self, scenario_name=''):
        """Return solver options
        """
        return {'msh': self._sdpm['msh'], 'bdies': self._sdpm['bdies'], 'pbl': self._sdpm['pbl'],
                'sol': self._sdpm['sol'], 'adj': self._sdpm['adj'], 'sym': self.isSym()}

    def get_number_of_nodes(self):
        """Return the number of surface nodes
        """
        nNodes = 0
        for body in self._sdpm['bdies']:
            nNodes += len(body.getNodes())
        return nNodes



def gaussian_chordwise(xyz, exponent=1.):
    """Respace an OpenVSP contour (TE -> LE -> TE) without changing its shape.

    Uses the same modified half-cosine law as SDPM2D NACA Gaussian spacing:
        x(s) = 1 - cos(0.5*pi*s**exponent).
    Both sides retain their original end points, including the former script's
    lower-surface endpoint after TE-point removal.
    """
    out = xyz.copy()

    for j in range(xyz.shape[1]):
        section = xyz[:, j, :]
        i_le = int(np.argmin(section[:, 0]))
        if not 2 <= i_le <= len(section) - 3:
            raise ValueError(f'Cannot locate LE in section {j}.')

        # Original contour is TE -> LE -> lower-surface end.
        for indices in (np.arange(i_le, -1, -1), np.arange(i_le, len(section))):
            old = section[indices]
            x_old = old[:, 0]
            if np.any(np.diff(x_old) <= 0.0):
                raise ValueError(f'Non-monotone chordwise coordinates in section {j}; '
                                 'cannot construct z(x) without altering the airfoil.')

            s = np.linspace(0.0, 1.0, len(indices))
            x_new = x_old[0] + (x_old[-1] - x_old[0]) * (1.0 - np.cos(0.5*np.pi*s**exponent))
            # x_new = x_old[0] + (x_old[-1] - x_old[0]) * 0.5 * (1.0 - np.cos(np.pi * s))
            out[indices, j, 0] = x_new
            out[indices, j, 1] = PchipInterpolator(x_old, old[:, 1])(x_new)
            out[indices, j, 2] = PchipInterpolator(x_old, old[:, 2])(x_new)

    return out

def sdpmflut_chordwise(xyz):
    """
    SDPMflut-like chordwise discretization of a TE -> LE -> TE contour.
    Resample both surfaces INCLUDING their respective TE endpoints.
    Retain the same number of points and use PCHIP in x for y and z.
    Call before removing the duplicate TE endpoint.
    """
    out = xyz.copy()

    for j in range(xyz.shape[1]):
        section = xyz[:, j, :]
        i_le = int(np.argmin(section[:, 0]))

        if not 2 <= i_le <= len(section) - 3:
            raise ValueError(f'Cannot locate LE in section {j}.')

        for indices in (np.arange(i_le, -1, -1), np.arange(i_le, len(section))):
            old = section[indices]
            x_old = old[:, 0]

            if np.any(np.diff(x_old) <= 0.0):
                raise ValueError(f'Non-monotone chordwise coordinates in section {j}.')

            s = np.linspace(0.0, 1.0, len(indices))
            x_new = x_old[0] + (x_old[-1] - x_old[0]) * (1.0 - np.cos(0.5 * np.pi * s))
            # x_new = x_old[0] + (x_old[-1] - x_old[0]) * 0.5 * (1.0 - np.cos(np.pi * s))

            out[indices, j, 0] = x_new
            out[indices, j, 1] = PchipInterpolator(x_old, old[:, 1])(x_new)
            out[indices, j, 2] = PchipInterpolator(x_old, old[:, 2])(x_new)

    return out

def sharpen_te(xyz):
    """Close the trailing edge by merging the upper and lower TE endpoints."""

    new_xyz = xyz.copy()

    gap = np.linalg.norm(xyz[0, :, :] - xyz[-1, :, :], axis=1)
    chord = np.ptp(xyz[:, :, 0], axis=0)
    print('Original maximum TE gap/chord:', np.max(gap / chord))
    if np.max(gap / chord) > 0.01:
        print('WARNING: TE gap exceeds 1% chord; midpoint sharpening changes the airfoil geometry appreciably.')

    for j in range(xyz.shape[1]):
        te_upper = xyz[0, j, :]
        te_lower = xyz[-1, j, :]

        te_mean = 0.5 * (te_upper + te_lower)

        new_xyz[0, j, :] = te_mean
        new_xyz[-1, j, :] = te_mean

    return new_xyz

newmesh = MeshAeroBuilder(**cfg1)
# newmesh = MeshAeroBuilder(**cfgdefault)
#newmesh = MeshAeroBuilder(**cfg_pazy)