"""
Unit tests for epidemic_model.math_functions
Run: pytest -v
"""

import numpy as np
import pytest

from epidemic_model import *
DEFAULT_SEED = 2026


# ==============================================================================
# STAGE 1 – Mathematical functions
# ==============================================================================

class TestVaccinationRate:
    def test_basic(self):
        assert calculate_vaccination_rate(800, 1000) == pytest.approx(0.8)

    def test_zero(self):
        assert calculate_vaccination_rate(0, 1000) == 0.0

    def test_full(self):
        assert calculate_vaccination_rate(500, 500) == 1.0

    def test_invalid_population(self):
        with pytest.raises(ValueError):
            calculate_vaccination_rate(10, 0)

    def test_invalid_count(self):
        with pytest.raises(ValueError):
            calculate_vaccination_rate(1200, 1000)


class TestVaccinatedRisk:
    def test_basic(self):
        # p_v = (1 - E) * p_u = 0.2 * 0.10 = 0.02
        assert calculate_vaccinated_risk(0.10, 0.80) == pytest.approx(0.02)

    def test_perfect_vaccine(self):
        assert calculate_vaccinated_risk(0.10, 1.0) == 0.0

    def test_no_effect(self):
        assert calculate_vaccinated_risk(0.10, 0.0) == pytest.approx(0.10)

    def test_invalid_inputs(self):
        with pytest.raises(ValueError):
            calculate_vaccinated_risk(1.5, 0.8)
        with pytest.raises(ValueError):
            calculate_vaccinated_risk(0.1, -0.1)


class TestEffectiveProbability:
    def test_basic(self):
        # p_eff = p_u * (1 - q*E) = 0.10 * (1 - 0.8*0.8) = 0.10 * 0.36 = 0.036
        assert calculate_effective_probability(0.10, 0.80, 0.80) == pytest.approx(0.036)

    def test_no_vaccination(self):
        assert calculate_effective_probability(0.10, 0.0, 0.80) == pytest.approx(0.10)


class TestInfectionProbability:
    def test_basic(self):
        p_eff = 0.036
        k = 30
        expected = 1 - (1 - p_eff) ** k
        assert calculate_infection_probability(p_eff, k) == pytest.approx(expected)

    def test_zero_contacts(self):
        assert calculate_infection_probability(0.1, 0) == 0.0

    def test_invalid(self):
        with pytest.raises(ValueError):
            calculate_infection_probability(0.1, -1)


class TestReproductionNumber:
    def test_re(self):
        # Re = R0 * (1 - q*E) = 3 * (1 - 0.8*0.8) = 3 * 0.36 = 1.08
        assert calculate_re(3, 0.80, 0.80) == pytest.approx(1.08)

    def test_critical_threshold(self):
        # q_crit = (1 - 1/R0) / E = (1 - 1/3) / 0.8 ≈ 0.8333
        assert calculate_critical_vaccination_rate(3, 0.80) == pytest.approx(0.833333, abs=1e-5)

    def test_critical_when_r0_le_1(self):
        assert calculate_critical_vaccination_rate(0.5, 0.8) == 0.0

    def test_critical_when_e_zero(self):
        assert calculate_critical_vaccination_rate(3, 0.0) is None

    def test_classify(self):
        assert classify_epidemic(1.5) == "Growing epidemic"
        assert classify_epidemic(0.8) == "Declining epidemic"
        assert classify_epidemic(1.0) == "Epidemic at threshold"


# ==============================================================================
# STAGE 2 – Network functions
# ==============================================================================

class TestRandomNetwork:
    def test_shape_and_symmetry(self):
        N, k_avg = 50, 4
        adj = create_random_network(N, k_avg, seed=42)
        assert adj.shape == (N, N)
        assert np.allclose(adj, adj.T)          # undirected
        assert np.all(np.diag(adj) == 0)        # no self-loops
        assert set(np.unique(adj)).issubset({0, 1})

    def test_reproducibility(self):
        a1 = create_random_network(40, 5, seed=DEFAULT_SEED)
        a2 = create_random_network(40, 5, seed=DEFAULT_SEED)
        assert np.array_equal(a1, a2)

    def test_invalid(self):
        with pytest.raises(ValueError):
            create_random_network(1, 0)
        with pytest.raises(ValueError):
            create_random_network(10, 10)  # k_avg must be < N


class TestClusteredNetwork:
    def test_shape_and_symmetry(self):
        N, n_clusters = 100, 10
        adj = create_clustered_network(N, num_clusters=n_clusters, seed=42)
        assert adj.shape == (N, N)
        assert np.allclose(adj, adj.T)
        assert np.all(np.diag(adj) == 0)

    def test_invalid_not_divisible(self):
        with pytest.raises(ValueError):
            create_clustered_network(100, num_clusters=7)  # 100 % 7 != 0


class TestLocalUnvaccinatedShare:
    def test_basic(self):
        # Simple line: 0--1--2
        adj = np.array([
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0],
        ])
        # node 0 vaccinated, 1 & 2 unvaccinated
        vaccinated = np.array([True, False, False])
        u = calculate_local_unvaccinated_share(adj, vaccinated)
        # node 0 has 1 neighbor (node 1) → unvaccinated → u=1.0
        # node 1 has 2 neighbors (0 vax, 2 unvax) → u=0.5
        # node 2 has 1 neighbor (node 1) → unvaccinated → u=1.0
        assert u[0] == pytest.approx(1.0)
        assert u[1] == pytest.approx(0.5)
        assert u[2] == pytest.approx(1.0)


class TestNetworkInfectionRisk:
    def test_already_infected_zero_risk(self):
        adj = np.ones((3, 3), dtype=int) - np.eye(3, dtype=int)
        vaccinated = np.array([False, False, False])
        infected = np.array([True, False, False])
        risk = calculate_network_infection_risk(adj, vaccinated, infected, p_u=0.2, E=0.8)
        assert risk[0] == 0.0          # already infected
        assert risk[1] > 0.0
        assert risk[2] > 0.0


# ==============================================================================
# STAGE 3 – SIR simulations
# ==============================================================================

class TestHomogeneousSIR:
    def test_keys_and_shapes(self):
        result = simulate_sir_model(N=1000, I0=10, q=0.5, beta=0.3, gamma=0.1, E=0.8, days=50)
        assert set(result.keys()) >= {"time", "S", "V", "I", "R", "total_susceptible"}
        assert len(result["time"]) == 51
        assert len(result["I"]) == 51

    def test_population_conservation(self):
        result = simulate_sir_model(N=500, I0=5, q=0.4, beta=0.25, gamma=0.1, E=0.7, days=30)
        total = result["S"] + result["V"] + result["I"] + result["R"]
        assert np.allclose(total, 500, atol=1e-6)

    def test_initial_conditions(self):
        N, I0, q = 1000, 20, 0.6
        result = simulate_sir_model(N=N, I0=I0, q=q, beta=0.2, gamma=0.1, E=0.8, days=10)
        N_v = int(round(N * q))
        assert result["I"][0] == I0
        assert result["V"][0] == N_v
        assert result["S"][0] == N - N_v - I0
        assert result["R"][0] == 0

    def test_invalid(self):
        with pytest.raises(ValueError):
            simulate_sir_model(N=100, I0=10, q=1.5, beta=0.2, gamma=0.1, E=0.8)
        with pytest.raises(ValueError):
            simulate_sir_model(N=100, I0=10, q=0.5, beta=-0.1, gamma=0.1, E=0.8)


class TestNetworkSIR:
    @pytest.fixture
    def small_network(self):
        N = 40
        adj = create_random_network(N, k_avg=4, seed=123)
        vaccinated = np.zeros(N, dtype=bool)
        vaccinated[:16] = True          # 40% vaccinated
        infected = np.zeros(N, dtype=bool)
        infected[0] = True              # 1 seed
        return adj, vaccinated, infected

    def test_keys_and_shapes(self, small_network):
        adj, vaccinated, infected = small_network
        result = simulate_network_sir(
            adj, vaccinated, infected,
            beta=0.15, gamma=0.1, vaccine_efficacy=0.8,
            days=20, seed=42
        )
        assert set(result.keys()) >= {"time", "S", "V", "I", "R", "total_susceptible"}
        assert len(result["I"]) == 21

    def test_population_conservation(self, small_network):
        adj, vaccinated, infected = small_network
        result = simulate_network_sir(
            adj, vaccinated, infected,
            beta=0.2, gamma=0.1, vaccine_efficacy=0.75,
            days=15, seed=7
        )
        total = result["S"] + result["V"] + result["I"] + result["R"]
        assert np.all(total == adj.shape[0])

    def test_reproducibility(self, small_network):
        adj, vaccinated, infected = small_network
        r1 = simulate_network_sir(adj, vaccinated, infected, 0.15, 0.1, 0.8, days=10, seed=99)
        r2 = simulate_network_sir(adj, vaccinated, infected, 0.15, 0.1, 0.8, days=10, seed=99)
        assert np.array_equal(r1["I"], r2["I"])