import openvsp as vsp
import numpy as np

from sdpm.gmsh import MeshLoader
import sdpm
# import funtofem


#OPENVSP API IN THE ENV

cfg1 = {
    'vspfile': '/home/jerome/lab/softwares/aeroprop/tests/x57_blaster/geometry/rectangularwingwithhighliftpropeller.vsp3',
    'compNames': {'wing': 'Wing'},
    'nchord': 200,
    'nspan': 50,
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
        nchord = cfg.pop('nchord', 50)
        nspan = cfg.pop('nspan', 10)
        meshtype = cfg.pop('meshtype', 'surface')
        isSym = cfg.pop('isSym', 0)
        if meshtype == 'surface':  # Possible options 'surface', 'volume'
            gmsh_filename = '/home/jerome/lab/softwares/aeroprop/tests/x57_blaster/geometry/rectangularwingwithhighliftpropeller.msh'
            # gmsh_filename = '/home/jerome/lab/softwares/AeroStructure/oas_tacs_wing/grad_verif.msh'
            #gmsh_filename = '/mnt/c/Users/jerom/Documents/Softwares/AeroStructure/Pazy/surface_mesh.msh'
            self.generate_gmshFile(
                vspfile, gmsh_filename, compNames, nchord, nspan, half_wing=isSym)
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

    def generate_gmshFile(self, vspfile, gmshfile, compNames, nchord=None, nspan=None, half_wing=True):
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

        # Sharpen trailing edge.
        xyz = sharpen_te(xyz, n_change=10)

        # Delete duplicated TE points.
        xyz = np.delete(xyz, -1, axis=0)

        # Delete duplicated te points
        print('First point:', xyz[0, 0, :])
        print('Last point:', xyz[-1, 0, :])
        print('TE distance:', np.linalg.norm(xyz[0, 0, :] - xyz[-1, 0, :]))
        xyz = np.delete(xyz, -1, axis=0)

        print('generate_gmshFile::Info: Number of points:',
              xyz.shape[0], 'number of sections:', xyz.shape[1])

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

def sharpen_te(xyz, n_change=10):
    """Sharpen the trailing edge of each spanwise airfoil section."""

    new_xyz = xyz.copy()

    for j in range(xyz.shape[1]):

        z_upper = xyz[:n_change, j, 2]
        z_lower = xyz[-1:-n_change-1:-1, j, 2]

        z_mean = (z_upper + z_lower) / 2.0
        tck = (z_upper - z_lower) / 2.0
        new_tck = np.linspace(0.0, tck[-1], n_change)

        new_xyz[:n_change, j, 2] = z_mean + new_tck
        new_xyz[-1:-n_change-1:-1, j, 2] = z_mean - new_tck

    return new_xyz

newmesh = MeshAeroBuilder(**cfg1)
# newmesh = MeshAeroBuilder(**cfgdefault)
#newmesh = MeshAeroBuilder(**cfg_pazy)