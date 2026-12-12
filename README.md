# Epidemic Spread Simulation on Contact Networks

**Investigating the Effects of Vaccination Coverage, Vaccination Strategies, and Network Structures on Epidemic Dynamics**

## Overview

This project explores how vaccination coverage, vaccination distribution, and contact network structures influence the spread of infectious diseases.

Using the **Susceptible–Infected–Recovered (SIR) model**, the project simulates epidemic dynamics under different vaccination scenarios and network configurations.

The main research question is:

> Does vaccination distribution matter beyond overall vaccination coverage, and how does contact network structure influence epidemic spreading?

The project consists of two main experiments:

- **Part 1:** Investigating how different vaccination coverage levels affect the infection curve.
- **Part 2:** Comparing Random Networks and Clustered Networks under Random Vaccination and Clustered Vaccination strategies.

The implementation uses Python, NumPy, NetworkX, Pandas, and Matplotlib.

---

## Research Questions

### Part 1 – Effect of Vaccination Coverage

How does changing the vaccination coverage **q** affect epidemic dynamics?

The experiment investigates how different proportions of vaccinated individuals influence:

- The maximum number of simultaneously infected individuals.
- The timing of the infection peak.
- The overall size of the epidemic.

The main outcome is the infection curve **I(t)**, which represents the number of currently infected individuals over time.

### Part 2 – Network Structure and Vaccination Distribution

Does the distribution of vaccinated individuals influence epidemic spreading even when overall vaccination coverage remains similar?

This experiment compares two network structures and two vaccination strategies.

**Network structures:**

- Random Network: Connections between individuals are generated randomly.
- Clustered Network: Individuals are organized into communities with relatively dense internal connections and fewer connections between communities.

**Vaccination strategies:**

- Random Vaccination: Individuals are selected randomly across the network.
- Clustered Vaccination: Vaccination is concentrated in selected groups or clusters.

This results in four experimental scenarios:

| Scenario | Network Structure | Vaccination Strategy |
|---|---|---|
| 1 | Random | Random |
| 2 | Random | Clustered |
| 3 | Clustered | Random |
| 4 | Clustered | Clustered |

---

## Mathematical Model

### 1. SIR Model

The project implements two approaches to epidemic simulation:

1. A classical SIR model with homogeneous mixing.
2. A network-based stochastic SIR model.

The population is divided into four compartments when vaccination is explicitly tracked:

- **S**: Susceptible and unvaccinated individuals.
- **V**: Vaccinated individuals who are not infected.
- **I**: Currently infected individuals.
- **R**: Recovered individuals.

The total population is:

$N=S(t)+V(t)+I(t)+R(t)$

### 2. Homogeneous Mixing SIR Model

In the homogeneous mixing model, individuals are assumed to interact uniformly with the population.

The infection dynamics are represented by:

$$
\begin{aligned}
\frac{dS}{dt} &= -\beta \frac{S I}{N} \\[6pt]
\frac{dV}{dt} &= -(1 - E)\beta \frac{V I}{N} \\[6pt]
\frac{dI}{dt} &= \beta \frac{S I}{N} + (1 - E)\beta \frac{V I}{N} - \gamma I \\[6pt]
\frac{dR}{dt} &= \gamma I
\end{aligned}
$$

where the total population $N = S(t) + V(t) + I(t) + R(t)$ remains constant ($\frac{dN}{dt} = 0$), and:

* **State Variables:**
  * $S(t)$: Unvaccinated susceptible individuals.
  * $V(t)$: Vaccinated susceptible individuals.
  * $I(t)$: Currently infected (infectious) individuals.
  * $R(t)$: Recovered (immune) individuals.
* **Parameters:**
  * $N$: Total population size.
  * $\beta$: Transmission rate per contact.
  * $\gamma$: Recovery rate.
  * $E \in [0, 1]$: Vaccine effectiveness in reducing susceptibility.
  * $t$: Continuous time.

In this formulation, vaccine effectiveness reduces the susceptibility of vaccinated individuals.

### 3. Network-Based Stochastic SIR Model

In the network-based model, individuals are represented as nodes, and edges represent contact relationships.

Unlike homogeneous mixing, infection can only spread between directly connected individuals.

The probability that a susceptible individual **i** becomes infected during one time step is:

$$P_i(\text{infection}) = 1 - (1 - \beta s_i)^{m_i}$$

where individual susceptibility $s_i$ depends on vaccination status and vaccine effectiveness $E \in [0, 1]$:

$$s_i = \begin{cases} 1, & \text{if individual } i \text{ is unvaccinated} \\[4pt] 1 - E, & \text{if individual } i \text{ is vaccinated} \end{cases}$$

* **Notation:**
  * $\beta \in [0, 1]$: Baseline transmission probability per infected contact per time step.
  * $s_i$: Relative susceptibility of individual $i$ ($s_i = 1 - \beta s_i$ is the per-contact infection probability).
  * $m_i$: Number of currently infected neighbors of individual $i$.
  * $E \in [0, 1]$: Vaccine effectiveness in reducing infection risk ($s_i = 1$ when $E = 0$ or unvaccinated; $s_i = 0$ under full protection $E = 1$).

Recovery is modeled using the recovery probability \(\gamma\) per time step.

This formulation assumes independent transmission attempts from infected neighbors and that vaccination reduces susceptibility rather than infectiousness.

---

## Network Construction and Visualization

The contact network is represented using an adjacency matrix:

$$
A_{ij} =
\begin{cases}
1, & \text{if individuals } i \text{ and } j \text{ are connected}, \\[6pt]
0, & \text{otherwise}.
\end{cases}
$$

The adjacency matrix is converted into a NetworkX graph:

```python
G = nx.from_numpy_array(adj_matrix)
```

For visualization, a subgraph containing the first 150 nodes is selected:

```python
display_count = 150

G_display = G.subgraph(
    range(display_count))
```

Node positions are calculated using the spring layout algorithm:

```python
pos = nx.spring_layout(
    G_display,
    seed=SEED)
```

Nodes are colored according to their initial status:

| Color | Meaning |
|---|---|
| Red | Initially infected |
| Green | Vaccinated and not initially infected |
| Orange | Unvaccinated and not initially infected |

The visualization provides an overview of how infected and vaccinated individuals are distributed throughout the contact network.

---

## Experimental Design

### Part 1: Vaccination Coverage

Different vaccination coverage levels $q$ are used to investigate their effects on epidemic dynamics.

For each vaccination level, the SIR model is simulated and the infection curve $I(t)$ is recorded.

The results are interpreted based on:

- Infection peak.
- Peak timing.
- Epidemic size.
- Changes in infection dynamics as vaccination coverage increases.

The expected effect is that higher vaccination coverage reduces the number of susceptible individuals and may decrease the infection peak and total number of infections.

### Part 2: Network Structure and Vaccination Strategy

Four scenarios are simulated:

1. Random Network + Random Vaccination.
2. Random Network + Clustered Vaccination.
3. Clustered Network + Random Vaccination.
4. Clustered Network + Clustered Vaccination.

The comparison focuses on how network topology and vaccination distribution jointly influence epidemic spreading.

To make the comparison meaningful, population size, vaccination coverage, initial infection conditions, and epidemic parameters should be kept comparable across scenarios.

---

## Local Unvaccinated Share

To investigate the distribution of unvaccinated individuals across local neighborhoods, the project calculates the local unvaccinated share \(u_i\).

It is defined as:

$$
u_i =
\frac{
    \text{Number of unvaccinated neighbors of } i
}{
    \text{Total number of neighbors of } i
}
$$

For example, if an individual has 10 neighbors and 3 of them are unvaccinated:

$$
u_i = \frac{3}{10} = 0.3
$$

Two statistical measures are used:

**Mean of $u_i$**

Measures the average proportion of unvaccinated neighbors across individuals.

**Standard Deviation of $u_i$**

Measures the variation in local unvaccinated shares across individuals.

- Low SD indicates relatively homogeneous local vaccination environments.
- High SD indicates substantial differences between local neighborhoods.

These measures help distinguish overall vaccination coverage from the local distribution of unvaccinated individuals.

### Observed Results

The following values were obtained from the simulation:

| Network | Vaccination Strategy | Mean $u_i$ | SD |
|---|---|---:|---:|
| Random | Random | 0.305 | 0.085 |
| Random | Clustered | 0.301 | 0.082 |
| Clustered | Random | 0.303 | 0.077 |
| Clustered | Clustered | 0.300 | 0.388 |

### Interpretation

The mean values are very similar across all four scenarios, ranging from 0.300 to 0.305.

This indicates that the average local unvaccinated share remains approximately 30% across the different network and vaccination configurations.

However, the standard deviation reveals a substantial difference.

The first three scenarios have relatively low SD values, ranging from 0.077 to 0.085.

In contrast, the Clustered Network + Clustered Vaccination scenario has a much higher SD of 0.388.

This suggests a highly heterogeneous distribution of unvaccinated individuals across local neighborhoods.

Some individuals may have very few unvaccinated neighbors, while others may be surrounded by a much higher proportion of unvaccinated individuals.

Such heterogeneity may create local pockets of vulnerability, potentially facilitating disease transmission when an infection enters these communities.

**Key insight:** Similar average local vaccination conditions do not necessarily imply similar vaccination distributions. The spatial organization of unvaccinated individuals may play an important role in epidemic dynamics.

Note that a high standard deviation alone does not establish that an epidemic will be larger. The infection curves and other epidemic outcome metrics must also be considered.

---

## Results and Discussion

The project investigates three interconnected factors:

**1. Vaccination coverage**

Increasing vaccination coverage generally reduces the susceptible population and can help limit epidemic spreading.

**2. Network structure**

The organization of contact relationships influences how infections propagate through the population. Clustered networks may facilitate transmission within densely connected communities.

**3. Vaccination distribution**

The spatial distribution of vaccinated and unvaccinated individuals can create different local exposure environments, even when overall vaccination coverage is similar.

The local unvaccinated share analysis provides additional information about this distribution and helps explain potential differences between the four experimental scenarios.

Overall, the project highlights the importance of considering both vaccination coverage and contact network structure when studying epidemic dynamics.

---

## Limitations

Several assumptions and limitations should be considered when interpreting the simulation results.

**1. Simplified disease dynamics**

The SIR model does not explicitly account for incubation periods, varying infectiousness, or reinfection.

**2. Simplified vaccine effectiveness**

The model assumes that vaccination reduces susceptibility. It does not necessarily capture all real-world vaccine effects, such as reductions in infectiousness or waning immunity.

**3. Idealized network structures**

Random and clustered networks are simplified representations of real-world social contact networks.

**4. Static contact network**

The network is assumed to remain unchanged during the simulation. In reality, human contact patterns may change during an epidemic.

**5. Stochastic variability**

Network generation, vaccination allocation, initial infection locations, and transmission events may introduce randomness into the results. Multiple simulation runs with different random seeds are useful for assessing the robustness of the findings.

**6. Local unvaccinated share as an indirect measure**

The local unvaccinated share measures the vaccination composition of an individual's neighborhood. It is not a direct measure of infection risk, which also depends on contact patterns, transmission probabilities, and the location of infected individuals.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computations and matrix operations |
| NetworkX | Network generation, graph analysis, and visualization |
| Pandas | Data handling and analysis |
| Matplotlib | Data visualization |

---

## Project Structure

```text
epidemic-spread-simulation/
│
├── notebooks/
│   ├── ...
│
├── src/
│   └── epidemic_model/
│       ├── __init__.py
│       └── math_functions.py
├── tests/
│   └── __init__.py
│   └── math_functions.py
├── .gitignore
├── pyproject.toml
└── README.md
└── requirements.txt
└── LICENSE
```
The `notebooks/` directory contains the experimental workflow, simulations, and result visualizations.

The `src/epidemic_model/` directory contains reusable mathematical and simulation functions.

## Notebooks

| Notebook | Content |
|----------|---------|
| `01_mathematical_model.ipynb` | Core formulas and theoretical foundations |
| `02_random_network.ipynb` | Infection risk on random (Erdős–Rényi) networks |
| `03_clustered_network.ipynb` | Clustered networks and clustered vaccination |
| `04_sir_model_comparison.ipynb` | Full SIR dynamics (Part 1 & Part 2 experiments) |

---

## Installation

```bash
git clone https://github.com/lhkha/epidemic-spread-simulation.git
cd epidemic-spread-simulation

python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
pip install -e .

---

## Running the Project

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` directory and execute the cells in order.

The experiments cover:

- SIR epidemic simulations.
- Network generation and visualization.
- Vaccination coverage comparisons.
- Random and clustered vaccination strategies.
- Local unvaccinated share analysis.

---

## Reproducibility

Random seeds are used where appropriate to make stochastic simulations more reproducible.

For meaningful comparisons:

- Use consistent epidemic parameters across scenarios.
- Maintain comparable vaccination coverage.
- Keep initial infection conditions consistent.
- Compare network properties such as average degree and clustering coefficient.
- Consider multiple simulation runs to account for stochastic variability.

---

## Conclusion

This project demonstrates how mathematical epidemic models and network science can be combined to investigate infectious disease transmission.

The experiments highlight that epidemic outcomes depend not only on the overall vaccination coverage but also on the structure of social contact networks and the distribution of vaccinated individuals.

In particular, the local unvaccinated share analysis illustrates how similar average vaccination conditions can coexist with substantially different levels of local heterogeneity.

The central takeaway is:

**Effective vaccination strategies should consider not only how many individuals are vaccinated, but also how vaccination is distributed across the contact network.**

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.