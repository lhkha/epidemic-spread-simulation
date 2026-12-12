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
# Default seed for reproducibility across all stochastic functions
DEFAULT_SEED = 2026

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


def calculate_infection_probability(p_eff: float, k: int) -> float:
    """
    Calculate cumulative infection probability over k independent contacts: 1 - (1 - p)^k.
    Parameters:
    - p_eff : (float) Effective infection probability per contact.
    - k : (int) Number of contacts.
    - Returns: (float) Cumulative infection probability.
    """
    if not 0 <= p_eff <= 1:
        raise ValueError("Single-contact probability p_eff must be between 0 and 1.")
    if k < 0:
        raise ValueError("Number of contacts k must be non-negative.")
    return 1.0 - (1.0 - p_eff) ** k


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

def calculate_critical_vaccination_rate(R0: float, E: float) -> float | None:
    """
    Calculate the theoretical vaccination threshold when Re = 1: q_crit = (1 - 1/R0) / E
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

def classify_epidemic(Re: float) -> str:
    """
    Classify the epidemic according to Re.
    Re > 1 : Epidemic grows
    Re = 1 : Epidemic remains at threshold
    Re < 1 : Epidemic declines
    """
    if not isinstance(Re, (int, float)):
        raise ValueError("Re must be a number.")
    if Re > 1:
        return "Growing epidemic"
    elif Re < 1:
        return "Declining epidemic"
    else:
        return "Epidemic at threshold"


# ==============================================================================
# STAGE 2: CONTACT NETWORK STRUCTURE
# ==============================================================================

def create_random_network(N: int, k_avg: int, seed: int = DEFAULT_SEED) -> np.ndarray:    
    """
    Creates an adjacency matrix for an undirected Erdos-Renyi random graph. No self-loops.
    Parameters:
        N: Total number of nodes in the network.
        k_avg: Target average degree (avg number of connections per node).
        seed (int): Default value = DEFAULT_SEED. Used to get the same random network when running the function again.
    Returns:
        adj_matrix: An N x N matrix of 0s and 1s (1 = connected, 0 = not connected).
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
    seed: int = DEFAULT_SEED) -> np.ndarray:
    """
   Create a random network where people are divided into different clusters.
   People in the same cluster have a higher chance of being connected, while people from different clusters have a much lower chance.
    Parameters:
        N (int): Total number of people (nodes) in the network.
        p_intra (float): Default value = 0.25. The probability of a connection between two people in the same cluster. This value can be changed when calling the function.
        p_inter (float): Default value = 0.005. The probability of a connection between two people in different clusters. This value can be changed when calling the function.
        num_clusters (int): Default value = 10. The number of groups the people are divided into. This value can also be changed when calling the function.
        seed (int): Default value = DEFAULT_SEED. Used to get the same random network when running the function again.
    Returns:
        np.ndarray: An N x N adjacency matrix.
                    A[i, j] = 1 if person i is connected to person j.
                    A[i, j] = 0 if there is no connection.
    """
    if N <= 1:
        raise ValueError("N must be greater than 1.")
    if not 1 <= num_clusters <= N:
        raise ValueError("num_clusters must be between 1 and N.")
    if N % num_clusters != 0:
        raise ValueError("N must be divisible by num_clusters.")
    if not 0 <= p_intra <= 1 or not 0 <= p_inter <= 1:
        raise ValueError("p_intra and p_inter must be between 0 and 1.")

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


def calculate_local_unvaccinated_share(
    adj_matrix: np.ndarray,
    vaccinated_mask: np.ndarray) -> np.ndarray:
    """
    Calculate the proportion of unvaccinated contacts (u_i) for each person in the network.
    This metric measures the local exposure of each individual to unvaccinated peers.
    Parameters:
        adj_matrix (np.ndarray): The adjacency matrix showing which people are connected to each other.
        vaccinated_mask (np.ndarray): Shows whether each person is vaccinated (True) or not (False).
    Returns:
        np.ndarray: An array containing the proportion of unvaccinated contacts (between 0 and 1) for each person.
    """
    N = adj_matrix.shape[0]
    if adj_matrix.shape != (N, N) or len(vaccinated_mask) != N:
        raise ValueError("All input arrays must have compatible sizes.")
    # Binary indicator for unvaccinated individuals: U_j = 1 if unvaccinated, 0 otherwise
    unvaccinated = (~vaccinated_mask).astype(int)
    # Total number of contacts per individual: k_i
    degree = adj_matrix.sum(axis=1)
    # Number of unvaccinated contacts per individual: sum_j(A_ij * U_j)
    unvaccinated_contacts = adj_matrix @ unvaccinated
    # Proportion of unvaccinated contacts: u_i = unvaccinated_contacts / k_i (0.0 if isolated)
    return np.divide(
        unvaccinated_contacts,
        degree,
        out=np.zeros_like(degree, dtype=float),
        where=degree > 0)

def calculate_network_infection_risk(
    adj_matrix: np.ndarray,
    vaccinated_mask: np.ndarray,
    infected_mask: np.ndarray,
    p_u: float,
    E: float) -> np.ndarray:
    """
    Calculate the infection probability for each person in the network.
    The infection risk depends on how many infected people are connected to each person and whether they have been vaccinated or not.
    Parameters:
        adj_matrix (np.ndarray): The adjacency matrix showing which people are connected to each other.
        vaccinated_mask (np.ndarray): Shows whether each person is vaccinated (True) or not (False).
        infected_mask (np.ndarray): Shows whether each person is currently infected (True) or not (False).
        p_u (float): Infection probability from one infected contact for an unvaccinated person.
        E (float): Vaccine effectiveness in reducing the infection risk. Default value is not set; it must be provided.
    Returns:
        np.ndarray: An array containing the infection probability for each person in the network.
    """
    N = adj_matrix.shape[0]
    if adj_matrix.shape != (N, N) or len(vaccinated_mask) != N or len(infected_mask) != N:
        raise ValueError("All input arrays must have compatible sizes.")
    if not 0 <= p_u <= 1 or not 0 <= E <= 1:
        raise ValueError("p_u and E must be between 0 and 1.")
    # Number of infected contacts per individual: k_i
    infected_contacts = adj_matrix @ infected_mask.astype(int)
    # Individual single-contact susceptibility p_i (p_v if vaccinated, else p_u)
    p_v = calculate_vaccinated_risk(p_u, E)
    p_individual = np.where(vaccinated_mask, p_v, p_u)
    # Cumulative infection probability for each individual
    infection_probs = 1.0 - (1.0 - p_individual) ** infected_contacts
    infection_probs[infected_mask] = 0.0  # Those who are already infected are not counted as being at risk of new infection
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
    days: int = 100) -> dict:
    """
    Discrete-time SIR model with vaccination (forward-Euler / difference equations).
    This is a **discrete approximation** of the continuous SIR system, using a
    fixed time step of 1 day. It is suitable for illustration and moderate
    parameter values. When beta or gamma are large (order 1 or higher), the
    step can become stiff; results should then be interpreted with care or a
    smaller effective step / ODE solver should be used.
    Compartments:
    -------------
    S : unvaccinated susceptible
    V : vaccinated susceptible
    I : infectious
    R : recovered
    Update rules (per day)
    ----------------------
    new_inf_S = min(S, beta * S * I / N)
    new_inf_V = min(V, (1 - E) * beta * V * I / N)
    new_rec   = min(I, gamma * I)
    
    Parameters:
    N : int. Total population.
    I0 : int. Initial number of infected individuals.
    q : float. Vaccination coverage in [0, 1].
    beta : float. Transmission rate (>= 0).
    gamma : float. Recovery rate (>= 0).
    E : float. Vaccine efficacy in [0, 1] (reduces susceptibility).
    days : int. Number of days to simulate.

    Returns: dict
        Keys: time, S, V, I, R, total_susceptible
    """
    if not 0 <= q <= 1 or not 0 <= E <= 1:
        raise ValueError("q and E must be between 0 and 1.")
    if not 0 <= I0 <= N:
        raise ValueError("I0 must be between 0 and N.")
    if days <= 0 or not isinstance(days, int):
        raise ValueError("days must be a positive integer.")
    if beta < 0 or gamma < 0:
        raise ValueError("beta and gamma must not be negative.")
   
    N_v = int(round(N * q))
    if N <= 0:
            raise ValueError("N must be greater than 0.")
    if N_v + I0 > N:
        raise ValueError("Vaccinated + initial infected cannot exceed total population N.")

    S = np.zeros(days + 1)
    V = np.zeros(days + 1)
    I = np.zeros(days + 1)
    R = np.zeros(days + 1)

    V[0] = N_v
    I[0] = I0
    S[0] = N - N_v - I0
    R[0] = 0

    for t in range(days):
        new_inf_S = min(S[t], (beta * S[t] * I[t]) / N)
        new_inf_V = min(V[t], ((1.0 - E) * beta * V[t] * I[t]) / N)
        new_rec = min(I[t], gamma * I[t])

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
        "total_susceptible": S + V}
    

def simulate_network_sir(
    adj_matrix: np.ndarray,
    vaccinated_mask: np.ndarray,
    initial_infected_mask: np.ndarray,
    beta: float,
    gamma: float,
    vaccine_efficacy: float,
    days: int = 100,
    seed: int = DEFAULT_SEED) -> dict:
    """
    Simulate how a disease spreads through a contact network over time using an SIR model
    with vaccinated and unvaccinated individuals.

    The model tracks susceptible groups and infection states per day:
        S: Susceptible people who are not vaccinated and not infected.
        V: Susceptible people who are vaccinated but not infected.
        I: People who are currently infected.
        R: People who have recovered.

    Parameters:
        adj_matrix (np.ndarray): Square adjacency matrix of shape (N, N) representing the contact network.
        vaccinated_mask (np.ndarray): Boolean or binary array of length N indicating vaccinated nodes.
        initial_infected_mask (np.ndarray): Boolean or binary array of length N indicating initially infected nodes.
        beta (float): Per-contact transmission probability, between 0 and 1.
        gamma (float): Daily recovery probability, between 0 and 1.
        vaccine_efficacy (float): Vaccine effectiveness in reducing transmission susceptibility, between 0 and 1.
        days (int): Number of days to simulate. Default value is 100 days.
        seed (int): Random seed for reproducibility. Default value is 0.

    Returns:
        dict: A dictionary containing arrays for every day ("time", "S", "V", "I", "R")
              as well as "total_susceptible" (S + V).
    """
    adj_matrix = np.asarray(adj_matrix)
    vaccinated_mask = np.asarray(vaccinated_mask, dtype=bool)
    initial_infected_mask = np.asarray(initial_infected_mask, dtype=bool)

    if adj_matrix.ndim != 2 or adj_matrix.shape[0] != adj_matrix.shape[1]:
        raise ValueError("adj_matrix must be a square 2D array.")
    n = adj_matrix.shape[0]
    if n <= 0:
        raise ValueError("Network size n must be greater than 0.")
    if vaccinated_mask.shape != (n,) or initial_infected_mask.shape != (n,):
        raise ValueError("vaccinated_mask and initial_infected_mask must have length equal to n.")
    if not 0 <= beta <= 1 or not 0 <= gamma <= 1:
        raise ValueError("beta and gamma must be between 0 and 1.")
    if not 0 <= vaccine_efficacy <= 1:
        raise ValueError("vaccine_efficacy must be between 0 and 1.")
    if not isinstance(days, int) or isinstance(days, bool) or days <= 0:
        raise ValueError("days must be a positive integer.")

    rng_local = np.random.default_rng(seed)

    infected = initial_infected_mask.copy()
    recovered = np.zeros(n, dtype=bool)
    susceptible_unvax = (~vaccinated_mask) & (~infected) & (~recovered)
    susceptible_vax = vaccinated_mask & (~infected) & (~recovered)

    susceptibility = np.where(vaccinated_mask, 1.0 - vaccine_efficacy, 1.0)

    S = np.zeros(days + 1, dtype=int)
    V = np.zeros(days + 1, dtype=int)
    I = np.zeros(days + 1, dtype=int)
    R = np.zeros(days + 1, dtype=int)

    S[0] = int(susceptible_unvax.sum())
    V[0] = int(susceptible_vax.sum())
    I[0] = int(infected.sum())
    R[0] = int(recovered.sum())

    for t in range(days):
        infectious_neighbours = adj_matrix @ infected.astype(int)
        p_infection = 1.0 - (1.0 - beta * susceptibility) ** infectious_neighbours

        currently_susceptible = susceptible_unvax | susceptible_vax
        new_infections = currently_susceptible & (rng_local.random(n) < p_infection)
        new_recoveries = infected & (rng_local.random(n) < gamma)

        susceptible_unvax[new_infections] = False
        susceptible_vax[new_infections] = False
        infected[new_infections] = True
        infected[new_recoveries] = False
        recovered[new_recoveries] = True

        S[t + 1] = int(susceptible_unvax.sum())
        V[t + 1] = int(susceptible_vax.sum())
        I[t + 1] = int(infected.sum())
        R[t + 1] = int(recovered.sum())

    return {
        "time": np.arange(days + 1),
        "S": S,
        "V": V,
        "I": I,
        "R": R,
        "total_susceptible": S + V,}