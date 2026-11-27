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

qs = 0.5 * 1.225 * 29.838**2 * 3.048 * 0.7141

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



