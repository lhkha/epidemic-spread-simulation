"""
Epidemic Model - Mathematical Functions

Project: Vaccination Coverage and Herd Immunity

This module contains the mathematical functions used throughout the vaccination network simulation project.

Model assumptions:
- Homogeneous mixing
- Constant population size
- Vaccination reduces susceptibility
- Independent contacts
"""

import numpy as np

# ==============================================================================
# STAGE 1: HOMOGENEOUS MIXING & STOCHASTIC PROBABILITIES
# ==============================================================================

def calculate_vaccination_rate(N_v: int, N: int) -> float:
    """
    Calculate vaccination coverage q = N_v / N. 
    Parameters:
    - N_v : (int) Number of vaccinated individuals.
    - N : (int) Total population.
    - Returns: float: Vaccination rate between 0 and 1.
    """
    if N <= 0:
        raise ValueError("Population must be positive.")
    if not 0 <= N_v <= N:
        raise ValueError("Invalid vaccination count.")
    return N_v / N

def calculate_vaccinated_risk(p_u: float, E: float) -> float:
    """
    Calculate single-contact infection probability for a vaccinated person: p_v = (1 - E) * p_u.
    Parameters
    - p_u : (float) Infection probability for an unvaccinated person.
    - E : (float) Vaccine effectiveness between 0 and 1.
    - Returns: (float) Infection probability for a vaccinated person.
    """
    if not 0 <= p_u <= 1:
        raise ValueError("p_u must be between 0 and 1.")
    if not 0 <= E <= 1:
        raise ValueError("E must be between 0 and 1.")
    return (1 - E) * p_u


def calculate_effective_probability(p_u: float, q: float, E: float) -> float:
    """
    Calculate effective single-contact infection probability: p_eff = p_u * (1 - q * E).
    Parameters:
    - p_u : (float) Infection probability for unvaccinated individuals.
    - q : (float) Vaccination rate.
    - E : (float) Vaccine effectiveness.
    - Returns: (float) Effective infection probability per contact.
    """
    if not 0 <= p_u <= 1:
        raise ValueError("p_u must be between 0 and 1.")
    if not 0 <= q <= 1:
        raise ValueError("q must be between 0 and 1.")
    if not 0 <= E <= 1:
        raise ValueError("E must be between 0 and 1.")
    return p_u * (1.0 - q * E)


def calculate_infection_probability(p: float, k: int) -> float:
    """
    Calculate cumulative infection probability over k independent contacts: 1 - (1 - p)^k.
    Parameters:
    - p_eff : (float) Effective infection probability per contact.
    - k : (int) Number of contacts.
    - Returns: (float) Cumulative infection probability.
    """
    if not 0 <= p <= 1:
        raise ValueError("Single-contact probability p must be between 0 and 1.")
    if k < 0:
        raise ValueError("Number of contacts k must be non-negative.")
    return 1.0 - (1.0 - p) ** k


def calculate_re(R0: float, q: float, E: float) -> float:
    """
    Calculate effective reproduction number: Re = R0 * (1 - q * E).
    Parameters
    - R0 : (float) Basic reproduction number.
    - q : (float) Vaccination rate.
    - E : (float) Vaccine effectiveness.
    - Returns: (float) Effective reproduction number.
    """
    if R0 < 0:
        raise ValueError("Basic reproduction number R0 must be non-negative.")
    if not 0 <= q <= 1:
        raise ValueError("Vaccination coverage q must be between 0 and 1.")
    if not 0 <= E <= 1:
        raise ValueError("Vaccine efficacy E must be between 0 and 1.")
    return R0 * (1.0 - q * E)

def calculate_critical_vaccination_rate(R0, E):
    """
    Calculate the theoretical vaccination threshold: q_crit = (1 - 1/R0) / E
    The threshold is relevant when R0 > 1 and E > 0.
    Returns: float
    """
    if R0 <= 0:
        raise ValueError("R0 must be positive.")
    if not 0 <= E <= 1:
        raise ValueError("E must be between 0 and 1.")
    if R0 <= 1:
        return 0.0
    if E == 0:
        return None
    return (1 - 1 / R0) / E

def classify_epidemic(Re):
    """
    Classify the epidemic according to Re.
    Re > 1 : Epidemic grows
    Re = 1 : Epidemic remains at threshold
    Re < 1 : Epidemic declines
    """
    if Re > 1:
        return "Growing epidemic"

    elif Re < 1:
        return "Declining epidemic"

    else:
        return "Epidemic at threshold"


# ==============================================================================
# STAGE 2: CONTACT NETWORK STRUCTURE
# ==============================================================================

def create_random_network(N: int, k_avg: int, seed) -> np.ndarray:
    """
    Generate a symmetric, undirected Erdos-Renyi random adjacency matrix A_ij
    with expected average degree k_avg.
    """
    if N <= 1 or not 0 <= k_avg < N:
        raise ValueError("Invalid N or k_avg.")
    rng = np.random.default_rng(seed)
    p_edge = k_avg / (N - 1)
    upper = rng.random((N, N)) < p_edge
    upper = np.triu(upper, k=1)
    adj_matrix = (upper + upper.T).astype(int)
    return adj_matrix


def create_clustered_network(
    N: int,
    num_clusters: int = 10,
    p_intra: float = 0.25,
    p_inter: float = 0.005,
    seed: int = 42
) -> np.ndarray:
    """
    Generate a symmetric, undirected clustered adjacency matrix (Stochastic Block Model)
    with dense intra-cluster connections and sparse inter-cluster connections.
    """
    if N % num_clusters != 0:
        raise ValueError("N must be divisible by num_clusters.")
    rng = np.random.default_rng(seed)
    cluster_size = N // num_clusters
    prob_matrix = np.full((N, N), p_inter)

    for c in range(num_clusters):
        start = c * cluster_size
        end = start + cluster_size
        prob_matrix[start:end, start:end] = p_intra

    upper = rng.random((N, N)) < prob_matrix
    upper = np.triu(upper, k=1)
    adj_matrix = (upper + upper.T).astype(int)
    return adj_matrix


def calculate_network_infection_risk(
    adj_matrix: np.ndarray,
    vaccinated_mask: np.ndarray,
    infected_mask: np.ndarray,
    p_u: float,
    E: float
) -> np.ndarray:
    """
    Compute individual infection probability P_i = 1 - (1 - p_i)^{I_i} for each node i,
    where I_i = sum_j (A_ij * infected_j) is the number of infected neighbors.
    """
    # Number of infected contacts per individual: I_i
    infected_contacts = adj_matrix @ infected_mask.astype(int)

    # Individual single-contact susceptibility p_i (p_v if vaccinated, else p_u)
    p_v = calculate_vaccinated_risk(p_u, E)
    p_individual = np.where(vaccinated_mask, p_v, p_u)

    # Cumulative infection probability for each individual
    infection_probs = 1.0 - (1.0 - p_individual) ** infected_contacts
    return infection_probs


# ==============================================================================
# STAGE 3: COMPARTMENTAL SIR DYNAMICS (DISCRETE-TIME / EULER STEP)
# ==============================================================================

def simulate_sir_model(
    N: int,
    I0: int,
    q: float,
    beta: float,
    gamma: float,
    E: float,
    days: int = 100
) -> dict:
    """
    Simulate temporal SIR dynamics accounting for vaccinated (V) and unvaccinated (S)
    susceptible compartments with vaccine efficacy E.
    """
    S = np.zeros(days + 1)
    V = np.zeros(days + 1)
    I = np.zeros(days + 1)
    R = np.zeros(days + 1)

    N_v = int(round(N * q))
    V[0] = N_v
    I[0] = I0
    S[0] = N - N_v - I0
    R[0] = 0

    for t in range(days):
        new_inf_S = (beta * S[t] * I[t]) / N
        new_inf_V = ((1.0 - E) * beta * V[t] * I[t]) / N
        new_rec = gamma * I[t]

        S[t + 1] = max(0.0, S[t] - new_inf_S)
        V[t + 1] = max(0.0, V[t] - new_inf_V)
        I[t + 1] = max(0.0, I[t] + new_inf_S + new_inf_V - new_rec)
        R[t + 1] = R[t] + new_rec

    return {
        "time": np.arange(days + 1),
        "S": S,
        "V": V,
        "I": I,
        "R": R,
        "total_susceptible": S + V
    }