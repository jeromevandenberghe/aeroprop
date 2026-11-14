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











# #*****************************$$$




# # Drag scaling comparison:
# span = 3.048
# chord_ref = 0.7141
# area = span * chord_ref
# vinf = 27.84
# rho = 1.225

# qS = 0.5 * rho * vinf**2 * area
# AR = span**2 / area

# # Estimate CD0 for OVERFLOW at zero angle of attack.
# lift0 = np.interp(0.0, lift_data_blown_overflow[:, 0], lift_data_blown_overflow[:, 1])
# drag0 = np.interp(0.0, drag_data_blown_overflow[:, 0], drag_data_blown_overflow[:, 1])
# cd0_overflow = drag0 / qS - (lift0 / qS)**2 / (np.pi * AR)

# # Drag approximation: CD = CD0 + CL² / (pi AR).
# drag_scaling_aeroprop = datas[:, 1]**2 / (qS * np.pi * AR)
# drag_scaling_overflow = qS * cd0_overflow + np.interp(drag_data_blown_overflow[:, 0], lift_data_blown_overflow[:, 0], lift_data_blown_overflow[:, 1])**2 / (qS * np.pi * AR)
# drag_scaling_vspaerorotating = np.interp(drag_data_blown_vspaerorotating[:, 0], lift_data_blown_vspaerorotating[:, 0], lift_data_blown_vspaerorotating[:, 1])**2 / (qS * np.pi * AR)
# drag_scaling_vspaeroactuator = np.interp(drag_data_blown_vspaeroactuator[:, 0], lift_data_blown_vspaeroactuator[:, 0], lift_data_blown_vspaeroactuator[:, 1])**2 / (qS * np.pi * AR)
# drag_scaling_robin = np.interp(drag_data_blown_robin[:, 0], lift_data_blown_robin[:, 0], lift_data_blown_robin[:, 1])**2 / (qS * np.pi * AR)

# plt.figure(figsize=(11, 7))

# # Original drag.
# plt.plot(datas[:, 0], datas[:, 2], color='r', label='aeroprop')
# plt.plot(drag_data_blown_overflow[:, 0], drag_data_blown_overflow[:, 1], color='b', label='overflow')
# plt.plot(drag_data_blown_vspaerorotating[:, 0], drag_data_blown_vspaerorotating[:, 1], color='g', label='vspaero (rotating)')
# plt.plot(drag_data_blown_vspaeroactuator[:, 0], drag_data_blown_vspaeroactuator[:, 1], color='brown', label='vspaero (actuator)')
# plt.plot(drag_data_blown_robin[:, 0], drag_data_blown_robin[:, 1], color='purple', label='robin')

# # Drag scaling approximation.
# plt.plot(datas[:, 0], drag_scaling_aeroprop, '--', color='r', label='aeroprop scaling')
# plt.plot(drag_data_blown_overflow[:, 0], drag_scaling_overflow, '--', color='b', label='overflow scaling')
# plt.plot(drag_data_blown_vspaerorotating[:, 0], drag_scaling_vspaerorotating, '--', color='g', label='vspaero (rotating) scaling')
# plt.plot(drag_data_blown_vspaeroactuator[:, 0], drag_scaling_vspaeroactuator, '--', color='brown', label='vspaero (actuator) scaling')
# plt.plot(drag_data_blown_robin[:, 0], drag_scaling_robin, '--', color='purple', label='robin scaling')

# plt.xlabel('aoa (deg)')
# plt.ylabel('drag (N)')
# plt.legend(loc='best', fontsize=11)
# plt.savefig(os.path.join(thisdir, 'Results/drag_scaling_comparison.pdf'))
# plt.show()

# print('Aspect ratio =', AR)
# print('Estimated OVERFLOW CD0 =', cd0_overflow)