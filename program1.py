import numpy as np
import matplotlib.pyplot as plt
from scipy.special import sph_harm
from mpl_toolkits.mplot3d import Axes3D

def plot_spherical_harmonic(l, m):
    # Create a grid of θ (0 to π) and φ (0 to 2π)
    theta = np.linspace(0, np.pi, 200)
    phi = np.linspace(0, 2 * np.pi, 200)
    theta, phi = np.meshgrid(theta, phi)

    # Compute the spherical harmonic Y(l, m)
    Y_lm = sph_harm(m, l, phi, theta)
    prob_density = np.abs(Y_lm)**2  # Probability density

    # Convert to Cartesian coordinates for 3D plotting
    r = prob_density
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)

    # Plot the surface
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(x, y, z, rstride=2, cstride=2, facecolors=plt.cm.viridis(prob_density / prob_density.max()), alpha=0.9)
    ax.set_title(f"Spherical Harmonic: l={l}, m={m}", fontsize=14)
    ax.set_axis_off()
    plt.show()

# Example: plot for (l=3, m=2)
plot_spherical_harmonic(l=2, m=1)
