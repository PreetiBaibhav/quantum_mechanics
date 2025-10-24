import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
from scipy.integrate import simpson

# Constants
V0 = 50   # well depth
a = 1     # half-width of well
x = np.linspace(-5, 5, 1000)

def k(E): return np.sqrt(E)
def l(E): return np.sqrt(V0 - E)

def even_eq(E): return l(E) * np.tan(k(E) * a) - k(E) if 0 < E < V0 else 1e6
def odd_eq(E):  return l(E) + k(E) * np.tan(k(E) * a) if 0 < E < V0 else 1e6

# Search energy levels
guesses = np.linspace(0.1, V0-0.1, 300)
found = []

for guess in guesses:
    for eq, kind in [(even_eq, "even"), (odd_eq, "odd")]:
        try:
            E = fsolve(eq, guess)[0]
            if 0 < E < V0 and not any(abs(E - e[0]) < 0.2 for e in found):
                found.append((E, kind))
        except:
            pass

def get_psi(E, kind):
    if kind == "even":
        psi = np.piecewise(x, [abs(x) <= a, abs(x) > a],
            [lambda x: np.cos(k(E)*x),
             lambda x: np.cos(k(E)*a) * np.exp(-l(E)*(abs(x)-a))])
    else:
        psi = np.piecewise(x, [abs(x) <= a, abs(x) > a],
            [lambda x: np.sign(x)*np.sin(k(E)*abs(x)),
             lambda x: np.sign(x)*np.sin(k(E)*a) * np.exp(-l(E)*(abs(x)-a))])

    norm = np.sqrt(simpson(psi**2, x=x))
    return psi / norm

# Plot
plt.figure(figsize=(10, 7))
for i, (E, kind) in enumerate(sorted(found)):
    psi = get_psi(E, kind)
    plt.plot(x, psi + i*2.5, label=f"{kind.title()} {i+1} | E = {E:.2f}")
plt.title("Finite Potential Well: Normalized Eigenfunctions")
plt.xlabel("x")
plt.ylabel("ψ(x) + offset")
plt.grid(True)
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()




