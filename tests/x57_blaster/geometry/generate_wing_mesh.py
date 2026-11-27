"""Create a structured X-57 rectangular-wing mesh from the original DAT file.

Run: python3 build_x57_wing_gmsh_simple.py
Requires: numpy, scipy, gmsh, matplotlib (for plots).
"""

import os
import numpy as np
import gmsh
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt


# Configuration (all lengths in metres)
folder = os.path.dirname(os.path.abspath(__file__))
airfoil_file = os.path.join(folder, 'x57_maxwell_root_foil_nov19_2020_original.dat')
mesh_file = os.path.join(folder, 'rectangularwingwithhighliftpropeller.msh')

chord = 0.7141
span = 3.048
incidence_deg = -0.23512  # Original rectangular wing has zero geometric twist
nchord = 200         # Unique contour points at each spanwise station
nspan = 20            # Spanwise panel intervals across the full wing
span_cluster = 0.6    # 0: uniform; 1: cosine, clustered at both tips
te_start = 0.995       # Sharpen the last 5% of the chord
# te_start = 0.96       # Sharpen the last 5% of the chord

chord_spacing = 'gaussian'  # 'cosine', 'gaussian', or 'halfcosine'
gaussian_exponent = 0.7
make_plots = True


def read_airfoil(filename):
    coords = []
    with open(filename) as f:
        for line in f:
            values = line.replace(',', ' ').split()
            if len(values) < 2:
                continue
            try:
                coords.append([float(values[0]), float(values[1])])
            except ValueError:
                continue

    coords = np.array(coords)
    ile = np.argmin(coords[:, 0])
    if ile < 2 or ile > len(coords) - 3:
        raise ValueError('Check the airfoil DAT ordering: upper TE -> LE -> lower TE.')
    if np.any(np.diff(coords[:ile+1, 0]) >= 0) or np.any(np.diff(coords[ile:, 0]) <= 0):
        raise ValueError('DAT coordinates must be monotone in x along both surfaces.')
    return coords


def sharpen_te(coords):
    """Smoothly remove finite TE thickness without changing the first 95% chord."""
    result = coords.copy()
    ile = np.argmin(coords[:, 0])
    x_le = coords[ile, 0]
    x_te = coords[0, 0]
    gap = coords[0, 1] - coords[-1, 1]
    if gap < 0 or abs(coords[0, 0] - coords[-1, 0]) > 1e-8:
        raise ValueError('Unexpected trailing-edge geometry in DAT.')

    x_begin = x_le + te_start * (x_te - x_le)
    s = np.clip((coords[:, 0] - x_begin) / (x_te - x_begin), 0, 1)
    correction = 0.5 * gap * (3*s**2 - 2*s**3)
    result[:ile, 1] -= correction[:ile]
    result[ile+1:, 1] += correction[ile+1:]
    result[0, 1] = 0.5 * (coords[0, 1] + coords[-1, 1])
    result[-1, 1] = result[0, 1]
    print('Original TE gap/chord:', gap / (x_te - x_le))
    return result


def redistribute_chord(coords):
    """Redistribute both airfoil surfaces, then remove one duplicated TE point."""
    ile = np.argmin(coords[:, 0])
    n_upper = (nchord + 2) // 2
    n_lower = nchord + 2 - n_upper
    surfaces = [coords[:ile+1][::-1], coords[ile:]]  # LE -> TE
    new_surfaces = []

    for surface, n in zip(surfaces, [n_upper, n_lower]):
        s = np.linspace(0, 1, n)
        if chord_spacing == 'cosine':
            spacing = 0.5 * (1 - np.cos(np.pi * s))
        elif chord_spacing == 'halfcosine':
            spacing = 1 - np.cos(0.5 * np.pi * s)
        elif chord_spacing == 'gaussian':
            spacing = 1 - np.cos(0.5 * np.pi * s**gaussian_exponent)
        else:
            raise ValueError('Unknown chord_spacing.')
        x = surface[0, 0] + (surface[-1, 0] - surface[0, 0]) * spacing
        z = PchipInterpolator(surface[:, 0], surface[:, 1])(x)
        new_surfaces.append(np.column_stack((x, z)))

    upper, lower = new_surfaces
    contour = np.vstack((upper[::-1], lower[1:]))  # TE -> LE -> TE
    if np.linalg.norm(contour[0] - contour[-1]) > 1e-10:
        raise ValueError('Trailing edge did not close.')
    return contour[:-1]  # one unique TE point


def build_wing(section):
    s = np.linspace(0, 1, nspan + 1)
    s = (1 - span_cluster)*s + span_cluster*0.5*(1 - np.cos(np.pi*s))
    y = span*(s - 0.5)

    x = chord*section[:, 0]
    z = chord*section[:, 1]
    a = np.deg2rad(incidence_deg)
    x0 = 0.7*chord
    x_rot = x0 + (x - x0)*np.cos(a) + z*np.sin(a)
    z_rot = -(x - x0)*np.sin(a) + z*np.cos(a)

    xyz = np.zeros((nspan + 1, nchord, 3))
    xyz[:, :, 0] = x_rot
    xyz[:, :, 1] = y[:, None]
    xyz[:, :, 2] = z_rot
    print('Spanwise stations:', len(y))
    print('Min/max spanwise spacing [m]:', np.min(np.diff(y)), np.max(np.diff(y)))
    return xyz


def save_mesh(xyz):
    """Gmsh discrete QUAD4 surface with a physical trailing-edge line."""
    ids = np.arange(1, xyz.shape[0]*xyz.shape[1] + 1).reshape(xyz.shape[:2])
    te_ids = ids[:, 0]
    quads = []
    te_lines = []

    for j in range(nspan):
        te_lines.extend([int(te_ids[j]), int(te_ids[j+1])])
        for i in range(nchord):
            ip = (i + 1) % nchord
            quads.extend([int(ids[j, i]), int(ids[j+1, i]), int(ids[j+1, ip]), int(ids[j, ip])])

    coords = xyz.reshape(-1, 3)
    tags = ids.reshape(-1)
    on_te = np.isin(tags, te_ids)

    gmsh.initialize()
    try:
        gmsh.model.add('X57_rectangular_wing')
        gmsh.model.addDiscreteEntity(1, 1)
        gmsh.model.addDiscreteEntity(2, 2)
        gmsh.model.mesh.addNodes(1, 1, tags[on_te].tolist(), coords[on_te].flatten().tolist())
        gmsh.model.mesh.addNodes(2, 2, tags[~on_te].tolist(), coords[~on_te].flatten().tolist())
        gmsh.model.mesh.addElementsByType(1, 1, [], te_lines)
        gmsh.model.mesh.addElementsByType(2, 3, [], quads)
        gmsh.model.addPhysicalGroup(1, [1], 1)
        gmsh.model.setPhysicalName(1, 1, 'wTe')
        gmsh.model.addPhysicalGroup(2, [2], 2)
        gmsh.model.setPhysicalName(2, 2, 'Wing')
        gmsh.option.setNumber('Mesh.MshFileVersion', 2.2)
        gmsh.option.setNumber('Mesh.Binary', 0)
        gmsh.write(mesh_file)
    finally:
        gmsh.finalize()

    print('Mesh saved:', mesh_file)
    print('Nodes:', len(tags), '| QUAD4:', nspan*nchord, '| TE lines:', nspan)


def plot_airfoil(original, sharpened, section):
    closed = np.vstack((section, section[0]))
    plt.figure(figsize=(12, 5))
    plt.plot(original[:, 0], original[:, 1], 'k.-', markersize=3, label='Original DAT')
    plt.plot(sharpened[:, 0], sharpened[:, 1], 'b-', label='Sharpened airfoil')
    plt.plot(closed[:, 0], closed[:, 1], 'r.-', markersize=2, label='Mesh')
    plt.axis('equal')
    plt.xlabel('x/c')
    plt.ylabel('z/c')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, 'x57_airfoil_mesh.png'), dpi=180)

    plt.figure(figsize=(10, 5))
    plt.plot(original[:, 0], original[:, 1], 'k.-', markersize=3, label='Original DAT')
    plt.plot(sharpened[:, 0], sharpened[:, 1], 'b-', label='Sharpened airfoil')
    plt.plot(closed[:, 0], closed[:, 1], 'r.-', markersize=2, label='Mesh')
    plt.xlim(0.9, 1.005)
    plt.xlabel('x/c')
    plt.ylabel('z/c')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, 'x57_trailing_edge.png'), dpi=180)
    plt.show()


original = read_airfoil(airfoil_file)
sharpened = sharpen_te(original)
section = redistribute_chord(sharpened)
wing = build_wing(section)
save_mesh(wing)
if make_plots:
    plot_airfoil(original, sharpened, section)
