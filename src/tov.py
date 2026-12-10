import numpy as np
from src.eos import PolytropeEOS, M_SUN_KM

def newtonian_rhs(r: float, y: np.ndarray, eos: PolytropeEOS) -> np.ndarray:
    """Newtonian hydrostatic equilibrium: dy/dr = [dm/dr, dP/dr]."""
    m, P = y
    if P <= 0.0:
        return np.zeros(2)
    eps = eos.energy_density(P)
    dm_dr = 4.0 * np.pi * (r ** 2) * eps
    dP_dr = -(m * eps) / (r ** 2)
    return np.array([dm_dr, dP_dr])

def tov_rhs(r: float, y: np.ndarray, eos: PolytropeEOS) -> np.ndarray:
    """Relativistic Tolman-Oppenheimer-Volkoff (TOV) equations: dy/dr = [dm/dr, dP/dr]."""
    m, P = y
    if P <= 0.0:
        return np.zeros(2)
    eps = eos.energy_density(P)
    dm_dr = 4.0 * np.pi * (r ** 2) * eps
    dP_dr = -((eps + P) * (m + 4.0 * np.pi * (r ** 3) * P)) / (r * (r - 2.0 * m))
    return np.array([dm_dr, dP_dr])

def rk4_step(rhs_func, r: float, y: np.ndarray, dr: float, eos: PolytropeEOS) -> np.ndarray:
    """Single 4th-order Runge-Kutta step."""
    k1 = rhs_func(r, y, eos)
    k2 = rhs_func(r + 0.5 * dr, y + 0.5 * dr * k1, eos)
    k3 = rhs_func(r + 0.5 * dr, y + 0.5 * dr * k2, eos)
    k4 = rhs_func(r + dr, y + dr * k3, eos)
    return y + (dr / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

def solve_star(
    eps_c: float,
    eos: PolytropeEOS,
    relativistic: bool = True,
    dr: float = 1e-3,
    r0: float = 1e-5,
    r_max: float = 100.0,
):
    """Integrate outward from r0 until P <= 0 and interpolate exact surface radius R."""
    P_c = eos.pressure(eps_c)
    m0 = (4.0 / 3.0) * np.pi * (r0 ** 3) * eps_c
    y = np.array([m0, P_c], dtype=float)
    rhs = tov_rhs if relativistic else newtonian_rhs

    r_list = [r0]
    m_list = [m0]
    p_list = [P_c]

    r = r0
    while r < r_max:
        y_next = rk4_step(rhs, r, y, dr, eos)
        r_next = r + dr

        if y_next[1] <= 0.0:
            # Linear interpolation to pinpoint P(R) = 0
            frac = -y[1] / (y_next[1] - y[1])
            R_km = r + frac * dr
            M_km = y[0] + frac * (y_next[0] - y[0])

            r_list.append(R_km)
            m_list.append(M_km)
            p_list.append(0.0)
            return {
                "r": np.array(r_list),
                "m_solar": np.array(m_list) / M_SUN_KM,
                "P": np.array(p_list),
                "R_km": R_km,
                "M_solar": M_km / M_SUN_KM,
            }

        r = r_next
        y = y_next
        r_list.append(r)
        m_list.append(y[0])
        p_list.append(y[1])

    raise RuntimeError(f"Star did not reach surface before r_max={r_max} km.")