import numpy as np
import os 
import matplotlib.pyplot as plt 


plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
    "figure.figsize": (9, 6),
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
    "axes.linewidth": 1.2,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Blown wing results: 
thisdir = os.path.dirname(os.path.abspath(__file__))
datas = np.loadtxt(os.path.join(thisdir, 'Results/datas_blown_wing.txt'))

qs = 0.5 * 1.225 * 29.838**2 * 3.048 * 0.7141
AR = 3.048**2 / (3.048 * 0.7141)

# Lift vs angle of attack:
lift_data_blown_overflow = np.loadtxt(os.path.join(thisdir, 'References/lift_blown_wing_overflow.txt'))
lift_data_blown_vspaerorotating = np.loadtxt(os.path.join(thisdir, 'References/lift_blown_wing_vspaerorotating.txt'))
lift_data_blown_vspaeroactuator = np.loadtxt(os.path.join(thisdir, 'References/lift_blown_wing_vspaeroactuator.txt'))
lift_data_blown_robin = np.loadtxt(os.path.join(thisdir, 'References/lift_blown_wing_Robin.txt'))


plt.figure()
plt.plot(datas[:, 0], datas[:, 1] / qs, color='r', label='aeroprop')
plt.plot(lift_data_blown_overflow[:, 0], lift_data_blown_overflow[:, 1] / qs, color='b', label='overflow')
plt.plot(lift_data_blown_vspaerorotating[:, 0], lift_data_blown_vspaerorotating[:, 1] / qs, color='g', label='vspaero (rotating)')
plt.plot(lift_data_blown_vspaeroactuator[:, 0], lift_data_blown_vspaeroactuator[:, 1] / qs, color='brown', label='vspaero (actuator)')
plt.plot(lift_data_blown_robin[:, 0], lift_data_blown_robin[:, 1] / qs, color='purple', label='robin')
plt.xlabel('aoa (deg)')
plt.ylabel('cl (-)')
plt.legend(loc='best')
plt.ylim(0.0, 2.3)
plt.savefig(os.path.join(thisdir, 'Results/lift_blown_wing.pdf'))
plt.show()

# Drag vs angle of attack:
drag_data_blown_overflow = np.loadtxt(os.path.join(thisdir, 'References/drag_blown_wing_overflow.txt'))
drag_data_blown_vspaerorotating = np.loadtxt(os.path.join(thisdir, 'References/drag_blown_wing_vspaerorotating.txt'))
drag_data_blown_vspaeroactuator = np.loadtxt(os.path.join(thisdir, 'References/drag_blown_wing_vspaeroactuator.txt'))
drag_data_blown_robin = np.loadtxt(os.path.join(thisdir, 'References/drag_blown_wing_Robin.txt'))

plt.figure()
plt.plot(datas[:, 0], datas[:, 2] / qs, color='r', label='aeroprop')
plt.plot(drag_data_blown_overflow[:, 0], drag_data_blown_overflow[:, 1] / qs, color='b', label='overflow')
plt.plot(drag_data_blown_vspaerorotating[:, 0], drag_data_blown_vspaerorotating[:, 1] / qs, color='g', label='vspaero (rotating)')
plt.plot(drag_data_blown_vspaeroactuator[:, 0], drag_data_blown_vspaeroactuator[:, 1] / qs, color='brown', label='vspaero (actuator)')
plt.plot(drag_data_blown_robin[:, 0], drag_data_blown_robin[:, 1] / qs, color='purple', label='robin')
plt.xlabel('aoa (deg)')
plt.ylabel('cd (-)')
plt.legend(loc='best')
plt.savefig(os.path.join(thisdir, 'Results/drag_blown_wing.pdf'))
plt.show()

# Thrust and power vs angle of attack:
thrust = datas[:, 3]
power = datas[:, 4]

aoas_vect_overflow = np.array([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0])
CT_vect_overflow = np.array([0.282, 0.281, 0.286, 0.291, 0.299, 0.308])
CP_vect_overflow = np.array([0.308, 0.308, 0.310, 0.312, 0.315, 0.317])

rho = 1.225
rpm = 4550.0
n = rpm / 60.0
diameter = 0.576

thrust_overflow = CT_vect_overflow * rho * n**2 * diameter**4
power_overflow = CP_vect_overflow * rho * n**3 * diameter**5

# Thrust vs angle of attack:
plt.figure()
plt.plot(datas[:, 0], thrust, color='r', label='aeroprop')
plt.plot(aoas_vect_overflow, thrust_overflow, color='b', label='overflow')
plt.xlabel('aoa (deg)')
plt.ylabel('thrust (N)')
plt.legend(loc='best')
plt.savefig(os.path.join(thisdir, 'Results/thrust_blown_wing.pdf'))
plt.show()

# Power vs angle of attack:
plt.figure()
plt.plot(datas[:, 0], power, color='r', label='aeroprop')
plt.plot(aoas_vect_overflow, power_overflow, color='b', label='overflow')
plt.xlabel('aoa (deg)')
plt.ylabel('power (W)')
plt.legend(loc='best')
plt.savefig(os.path.join(thisdir, 'Results/power_blown_wing.pdf'))
plt.show()


# Clean wing results: 
thisdir = os.path.dirname(os.path.abspath(__file__))
datas = np.loadtxt(os.path.join(thisdir, 'Results/datas_clean_wing.txt'))

# Lift vs angle of attack:
lift_data_clean_overflow = np.loadtxt(os.path.join(thisdir, 'References/lift_clean_wing_overflow.txt'))
lift_data_clean_vspaero = np.loadtxt(os.path.join(thisdir, 'References/lift_clean_wing_vspaero.txt'))

plt.figure()

plt.plot(datas[:, 0], datas[:, 1] / qs, color='r', label='aeroprop')
# plt.plot(datas[:, 0], np.array([0.17312, 0.51011, 0.82595, 0.96616, 1.14895]), color='r', label='aeroprop')
plt.plot(lift_data_clean_overflow[:, 0], lift_data_clean_overflow[:, 1] / qs, color='b', label='overflow')
plt.plot(lift_data_clean_vspaero[:, 0], lift_data_clean_vspaero[:, 1] / qs, color='g', label='vspaero')
plt.xlabel('aoa (deg)')
plt.ylabel('cl (-)')
plt.legend(loc='best')
plt.savefig(os.path.join(thisdir, 'Results/lift_clean_wing.pdf'))
plt.show()

# Drag vs angle of attack:
drag_data_clean_overflow = np.loadtxt(os.path.join(thisdir, 'References/drag_clean_wing_overflow.txt'))
drag_data_clean_vspaero = np.loadtxt(os.path.join(thisdir, 'References/drag_clean_wing_vspaero.txt'))

plt.figure()
plt.plot(datas[:, 0], datas[:, 2] / qs, color='r', label='aeroprop')
plt.plot(drag_data_clean_overflow[:, 0], drag_data_clean_overflow[:, 1] / qs, color='b', label='overflow')
plt.plot(drag_data_clean_vspaero[:, 0], drag_data_clean_vspaero[:, 1] / qs, color='g', label='vspaero')
plt.xlabel('aoa (deg)')
plt.ylabel('cd (-)')
plt.legend(loc='best')
plt.savefig(os.path.join(thisdir, 'Results/drag_clean_wing.pdf'))
plt.show()

plt.figure()
plt.plot(datas[:, 0], datas[:, 2] / qs, color='b', label='CDi + CDf')
plt.plot(datas[:, 0], (datas[:, 1] / qs)**2 / (np.pi * AR) , color='r', label='CL² / pi AR + CDf')
plt.xlabel('aoa (deg)')
plt.ylabel('cd (-)')
plt.legend(loc='best')
plt.savefig(os.path.join(thisdir, 'Results/drag_components_clean_wing.pdf'))
plt.show()





# Viscous Cp plots:

# 0 deg:
Cpv = np.loadtxt(os.path.join(thisdir, '../../cp_viscous0.0_slice_1.dat'), delimiter=',')
Cpi = np.loadtxt(os.path.join(thisdir, '../../cp_inviscid0.0_slice_1.dat'), delimiter=',')
plt.figure()
plt.title('aoa = 0 deg')
plt.plot(Cpv[:, 0], Cpv[:, 2], color = 'r', label = 'Viscous')
plt.plot(Cpi[:, 0], Cpi[:, 2], color = 'b', label = 'Inviscid')
plt.xlabel('x/c')
plt.ylabel('Cp')
plt.legend(loc='best')
plt.savefig(os.path.join(thisdir, 'Results/Cp_0.0.pdf'))
plt.show()

# 5 deg:
Cpv = np.loadtxt(os.path.join(thisdir, '../../cp_viscous5.0_slice_1.dat'), delimiter=',')
Cpi = np.loadtxt(os.path.join(thisdir, '../../cp_inviscid5.0_slice_1.dat'), delimiter=',')
plt.figure()
plt.title('aoa = 5 deg')
plt.plot(Cpv[:, 0], Cpv[:, 2], color = 'r', label = 'Viscous')
plt.plot(Cpi[:, 0], Cpi[:, 2], color = 'b', label = 'Inviscid')
plt.xlabel('x/c')
plt.ylabel('Cp')
plt.legend(loc='best')
plt.savefig(os.path.join(thisdir, 'Results/Cp_5.0.pdf'))
plt.show()

# 10 deg:
Cpv = np.loadtxt(os.path.join(thisdir, '../../cp_viscous10.0_slice_1.dat'), delimiter=',')
Cpi = np.loadtxt(os.path.join(thisdir, '../../cp_inviscid10.0_slice_1.dat'), delimiter=',')
plt.figure()
plt.title('aoa = 10 deg')
plt.plot(Cpv[:, 0], Cpv[:, 2], color = 'r', label = 'Viscous')
plt.plot(Cpi[:, 0], Cpi[:, 2], color = 'b', label = 'Inviscid')
plt.xlabel('x/c')
plt.ylabel('Cp')
plt.legend(loc='best')
plt.savefig(os.path.join(thisdir, 'Results/Cp_10.0.pdf'))
plt.show()

# 15 deg:
Cpv = np.loadtxt(os.path.join(thisdir, '../../cp_viscous15.0_slice_1.dat'), delimiter=',')
Cpi = np.loadtxt(os.path.join(thisdir, '../../cp_inviscid15.0_slice_1.dat'), delimiter=',')
plt.figure()
plt.title('aoa = 15 deg')
plt.plot(Cpv[:, 0], Cpv[:, 2], color = 'r', label = 'Viscous')
plt.plot(Cpi[:, 0], Cpi[:, 2], color = 'b', label = 'Inviscid')
plt.gca().invert_yaxis()
plt.xlabel('x/c')
plt.ylabel('Cp')
plt.legend(loc='best')
plt.savefig(os.path.join(thisdir, 'Results/Cp_15.0.pdf'))
plt.show()