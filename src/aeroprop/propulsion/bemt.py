import bemt
import numpy as np


def run_bemt(pycfg, coordinates, plot_distributions=False):
    """
    Function running the BEMT solver.

    params:
    - pycfg: configuration of the BEMT simulation
    - coordinates: Cartesian coordinates (x, y, z) at which
      the wake velocity field is evaluated.
    - plot_distributions: plot radial aerodynamic distributions

    outputs:
    - va: axial velocity field
    - vr: radial velocity field
    - vu: tangential velocity field
    """
    cfg = bemt.parse_config(pycfg)
    driver = bemt.Driver(cfg)
    driver.run()

    print("Thrust = ", driver.get_thrust())
    print("Power = ", driver.get_power())

    if plot_distributions:
        import matplotlib.pyplot as plt

        geometry = pycfg["geometry"]

        r = np.asarray(geometry["radius_vect"])
        R_tip = geometry["radius_tip"]
        Omega = pycfg["freestream"]["Omega"]

        dT = np.asarray(driver.get_dT())
        dC = np.asarray(driver.get_dC())

        cl = np.asarray(driver.get_cl())
        cd = np.asarray(driver.get_cd())
        alpha = np.rad2deg(np.asarray(driver.get_alpha()))
        Re = np.asarray(driver.get_Re())

        # Radial distributions
        dr = (geometry["radius_tip"] - geometry["radius_hub"]) / (geometry["n_elements"] - 1)

        dT_dr = dT / dr
        dP_dr = Omega * dC / dr

        r_R = r / R_tip

        fig, axes = plt.subplots(2, 3, figsize=(15, 8))

        axes[0, 0].plot(r_R, dT_dr)
        axes[0, 0].set_ylabel(r"$dT/dr$ [N/m]")
        axes[0, 0].set_title("Thrust distribution")

        axes[0, 1].plot(r_R, dP_dr)
        axes[0, 1].set_ylabel(r"$dP/dr$ [W/m]")
        axes[0, 1].set_title("Power distribution")

        axes[0, 2].plot(r_R, cl)
        axes[0, 2].set_ylabel(r"$C_l$")
        axes[0, 2].set_title("Lift coefficient")

        axes[1, 0].plot(r_R, cd)
        axes[1, 0].set_ylabel(r"$C_d$")
        axes[1, 0].set_title("Drag coefficient")

        axes[1, 1].plot(r_R, alpha)
        axes[1, 1].set_ylabel(r"$\alpha$ [deg]")
        axes[1, 1].set_title("Angle of attack")

        axes[1, 2].plot(r_R, Re)
        axes[1, 2].set_ylabel(r"$Re$")
        axes[1, 2].set_title("Reynolds number")

        for ax in axes.flat:
            ax.set_xlabel(r"$r/R$")
            ax.grid(True)

        plt.tight_layout()
        plt.show()

    wake = driver.compute_wake(np.asarray(coordinates).ravel().tolist())

    va = np.asarray(wake.get_axial_velocity())
    vr = np.asarray(wake.get_radial_velocity())
    vu = np.asarray(wake.get_tangential_velocity())
   

    return va, vr, vu, driver.get_thrust(), driver.get_power()