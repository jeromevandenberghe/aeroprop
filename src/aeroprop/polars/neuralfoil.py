"""
This file is an interface between aeroprop and neuralfoil.
It contains the functions to generate the airfoil polars for
bemt and lifting line analysis.
"""

import neuralfoil as nf
import aerosandbox as asb
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from types import SimpleNamespace


def get_bemt_polars(aoa_bounds, Reynolds_bounds, n_aoa_vals=100, n_Re_vals=100, file_name=None, airfoil_name=None, xtr_lower=None, xtr_upper=None):
    """
    Function giving the polars in the input format required to perform bemt analysis:
    tables of Re, aoa, cl and cd. The bemt then interpolates the polars itself.
    """

    aoa_vect = np.linspace(aoa_bounds[0], aoa_bounds[1], n_aoa_vals)
    Re_vect = np.linspace(Reynolds_bounds[0], Reynolds_bounds[1], n_Re_vals)

    aoa_grid, Re_grid = np.meshgrid(aoa_vect, Re_vect, indexing="ij")

    if file_name and airfoil_name:
        raise RuntimeError('Choose between a dat file and an airfoil name, you cannot do both')
    elif not file_name and not airfoil_name:
        raise RuntimeError('Choose between a dat file and an airfoil name, but give one input')
    elif file_name and xtr_lower == None and xtr_upper == None:
        aero = nf.get_aero_from_dat_file(filename=file_name, alpha=aoa_grid.ravel(), Re=Re_grid.ravel())
    elif airfoil_name and xtr_lower == None and xtr_upper == None:
        aero = nf.get_aero_from_airfoil(airfoil=asb.Airfoil(airfoil_name), alpha=aoa_grid.ravel(), Re=Re_grid.ravel())
    elif file_name:
        aero = nf.get_aero_from_dat_file(filename=file_name, alpha=aoa_grid.ravel(), Re=Re_grid.ravel(), xtr_upper=xtr_upper, xtr_lower=xtr_lower)
    elif airfoil_name:
        aero = nf.get_aero_from_airfoil(airfoil=asb.Airfoil(airfoil_name), alpha=aoa_grid.ravel(), Re=Re_grid.ravel(), xtr_upper=xtr_upper, xtr_lower=xtr_lower)

    cl_matrix = np.asarray(aero["CL"]).reshape(n_aoa_vals, n_Re_vals)
    cd_matrix = np.asarray(aero["CD"]).reshape(n_aoa_vals, n_Re_vals)

    return Re_vect, aoa_vect, cl_matrix, cd_matrix


def get_liftingline_polars(aoa_bounds, Reynolds_bounds, n_aoa_vals=100, n_Re_vals=100, file_name=None, airfoil_name=None):
    """
    Function giving the polars in the input format required to perform lifting line analysis:
    interpolators of cl and clalpha as a function of (aoa, Reynolds).
    """

    aoa_vect = np.linspace(aoa_bounds[0], aoa_bounds[1], n_aoa_vals)
    Re_vect = np.linspace(Reynolds_bounds[0], Reynolds_bounds[1], n_Re_vals)

    aoa_grid, Re_grid = np.meshgrid(aoa_vect, Re_vect, indexing="ij")

    if file_name and airfoil_name:
        raise RuntimeError('Choose between a dat file and an airfoil name, you cannot do both')
    elif not file_name and not airfoil_name:
        raise RuntimeError('Choose between a dat file and an airfoil name, but give one input')
    elif file_name:
        aero = nf.get_aero_from_dat_file(filename=file_name, alpha=aoa_grid.ravel(), Re=Re_grid.ravel())
    elif airfoil_name:
        aero = nf.get_aero_from_airfoil(airfoil=asb.Airfoil(airfoil_name), alpha=aoa_grid.ravel(), Re=Re_grid.ravel())

    cl_matrix = np.asarray(aero["CL"]).reshape(n_aoa_vals, n_Re_vals)

    # Compute lift curve slope (per degree)
    cl_alpha_matrix = np.gradient(cl_matrix, aoa_vect, axis=0)

    # Build interpolators
    cl_interpolator = RegularGridInterpolator((aoa_vect, Re_vect), cl_matrix, bounds_error=False, fill_value=None)
    cl_alpha_interpolator = RegularGridInterpolator((aoa_vect, Re_vect), cl_alpha_matrix, bounds_error=False, fill_value=None)

    # Return object compatible with LiftingLine
    polar = SimpleNamespace(
        cl=lambda alpha, Re: cl_interpolator(np.column_stack((np.atleast_1d(alpha), np.atleast_1d(Re)))),
        cl_alpha=lambda alpha, Re: cl_alpha_interpolator(np.column_stack((np.atleast_1d(alpha), np.atleast_1d(Re))))
    )

    return polar

def check_airfoil_in_sandbox(name):
    airfoil = asb.Airfoil(name)

    if airfoil.coordinates is not None:
        print(f"{name}: available")
    else:
        print(f"{name}: not available")