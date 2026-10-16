import bemt 
import numpy as np

def run_bemt(pycfg, coordinates):
    """
    Function running the bemt solver

    params:
    -pycfg: configuration of the bemt simulation
    -coordinates: coordinates of the points at which 
    the wake velocity field is needed. These coordinates should
    be given in polar coordinates: (x, r, theta). x being the 
    distance from the prop downstream.

    outputs: 
    -va: axial velocity field
    -vr: radial velocity field
    -vu: tangential velocity field
    """
    cfg = bemt.parse_config(pycfg)
    driver = bemt.Driver(cfg)
    driver.run()
    wake = driver.compute_wake(coordinates.ravel().tolist())

    va = np.asarray(wake.get_axial_velocity())
    vr = np.asarray(wake.get_radial_velocity())
    vu = np.asarray(wake.get_tangential_velocity())

    return va, vr, vu
