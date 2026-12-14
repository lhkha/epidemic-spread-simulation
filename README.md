# Epidemic Spread Simulation on Contact Networks

**Investigating the Effects of Vaccination Coverage, Vaccination Strategies, and Network Structures on Epidemic Dynamics**

## Projektinformationen

- **Hochschule:** Technische Hochschule Nürnberg Georg Simon Ohm
- **Studiengang:** Social Data Science & Communication (B.Sc.)
- **Vorlesung:** B-SDC Simtools
- **Author:** Le Ho Khanh Ha and Argjend Kastrati

## AI Disclosure

**AI tools were used in a supporting capacity throughout this project.**

**AI was primarily used to assist with explaining technical concepts and understanding technical relationships. In addition, AI-generated suggestions and ideas were used as inspiration during the development of the code.**

**The implementation of the code, including its adaptation, integration, testing, and verification, was carried out independently by the project group. AI-generated suggestions were critically reviewed and adapted where necessary.**

**The project group assumes full responsibility for the content, code, and final implementation of the project.**

## Project Description

This project implements a simulation as part of the lecture "Simtools".

This project explores how vaccination coverage, vaccination distribution, and contact network structures influence epidemic spread across four notebooks:

* **Note 1 (`01`):** Function verification/explanation and **Experiment 1 – Influence of Vaccination Coverage** (how changing vaccination coverage $q$ affects the epidemic curve $I(t)$, peak size, peak timing, and final epidemic size).
* **Note 2 (`02`):** **Homogeneous-mixing** baseline and compartmental SIR formulation.
* **Note 3 (`03`):** **Random vs. clustered networks across four scenarios** (combining random/clustered networks with random/clustered vaccination), evaluating local unvaccinated exposure ($u_i$) and single-step infection risk.
* **Note 4 (`04`):** **Homogeneous-mixing SIR model** temporal dynamics (examining how coverage $q$, vaccine efficacy $E$, effective reproduction number $R_e$, and critical vaccination threshold $q_c$ shape the epidemic trajectory).

The implementation uses Python, NumPy, NetworkX, Pandas, and Matplotlib.

---

## Research Questions & Notebook Structure

### Note 1 – Function Verification & Experiment 1: Influence of Vaccination Coverage

How does changing vaccination coverage $q$ affect epidemic dynamics?

* Validates core helper/simulation functions and evaluates how varying $q$ influences:
* The maximum number of simultaneously infected individuals (infection peak).
* The timing of the infection peak.
* The overall size of the epidemic.


* Tracks the infection curve $I(t)$ over time.

### Note 2 – Homogeneous Mixing Framework

Establishes the baseline homogeneous-mixing assumptions and compartmental structure before extending the analysis to contact networks and temporal dynamics.

### Note 3 – Random vs. Clustered Networks Across Four Scenarios

Does vaccination clustering and network topology influence local exposure and initial risk even when overall vaccination coverage remains similar?

**Network structures:**

* **Random Network:** Connections between individuals are generated randomly.
* **Clustered Network:** Individuals are organized into communities with denser internal connections and sparser connections between communities.

**Vaccination strategies:**

* **Random Vaccination:** Vaccinated individuals are selected randomly across the network.
* **Clustered Vaccination:** Vaccination is concentrated in selected groups or clusters.

This defines four scenarios compared side by side:

| Scenario | Network Structure | Vaccination Strategy |
| --- | --- | --- |
| 1 | Random | Random |
| 2 | Random | Clustered |
| 3 | Clustered | Random |
| 4 | Clustered | Clustered |

### Note 4 – Homogeneous-Mixing SIR Model

Focuses on the **homogeneous-mixing SIR model** over time—analyzing how vaccination coverage ($q$) and vaccine effectiveness ($E$) affect $I(t)$, reduce the effective reproduction number ($R_e$), and determine the critical vaccination threshold ($q_c$) needed to bring $R_e < 1$.

---

## Mathematical Model

### 1. Compartmental SIR Formulation

When vaccination is explicitly represented, the population is divided into four compartments:

* **$S$:** Susceptible and unvaccinated individuals.
* **$V$:** Vaccinated individuals who are not infected.
* **$I$:** Currently infected individuals.
* **$R$:** Recovered individuals.

Total population size:

$$N = S(t) + V(t) + I(t) + R(t)$$

### 2. Homogeneous-Mixing SIR Model (Notes 2 & 4)

Under homogeneous mixing, individuals interact uniformly across the population:

$$\begin{aligned} \frac{dS}{dt} &= -\beta \frac{S I}{N} \\ \frac{dV}{dt} &= -(1 - E)\beta \frac{V I}{N} \\ \frac{dI}{dt} &= \beta \frac{S I}{N} + (1 - E)\beta \frac{V I}{N} - \gamma I \\ \frac{dR}{dt} &= \gamma I \end{aligned}$$

where:

The infection dynamics are represented by:

$$
\begin{aligned}
\frac{dS}{dt} &= -\beta \frac{S I}{N} \\
\frac{dV}{dt} &= -(1 - E)\beta \frac{V I}{N} \\
\frac{dI}{dt} &= \beta \frac{S I}{N} + (1 - E)\beta \frac{V I}{N} - \gamma I \\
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
* $t$: Time.



### 3. Network-Based Single-Step Infection Risk (Note 3)

In Note 3, individuals are nodes and contacts are edges in an adjacency matrix $A_{ij} \in \{0, 1\}$. The single-step infection probability for a susceptible individual $i$ is:

$$P_i(\text{infection}) = 1 - (1 - \beta s_i)^{m_i}$$

where relative susceptibility $s_i$ is:

$$s_i = \begin{cases} 1, & \text{if individual } i \text{ is unvaccinated} \\ 1 - E, 0, & \text{if individual } i \text{ is vaccinated} \end{cases}$$

* $\beta \in [0, 1]$: Baseline per-contact transmission probability per time step.
* $m_i$: Number of currently infected neighbors of individual $i$.
* $E \in [0, 1]$: Vaccine effectiveness in reducing infection risk.

---

## Network Construction and Visualization (Note 3)

The contact network is represented using an adjacency matrix:

$$
A_{ij} =
\begin{cases}
1, & \text{if individuals } i \text{ and } j \text{ are connected}, \\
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
| --- | --- |
| Red (`#ef4444`) | Currently / initially infected |
| Orange (`#f59e0b`) | Unvaccinated |
| Green (`#10b981`) | Vaccinated |

Red edges highlight potential transmission paths connected to infected nodes, allowing visual comparison across all four network–vaccination scenarios.

---

## Local Unvaccinated Share & Scenario Comparison (Note 3)

For each individual $i$, the local unvaccinated share $u_i$ is the fraction of $i$'s network neighbors who are unvaccinated:

$$u_i = \frac{\text{Number of unvaccinated neighbors of } i}{\text{Total number of neighbors of } i}$$

* **Mean of $u_i$ ($\mathbb{E}[u_i]$):** Average fraction of unvaccinated neighbors across individuals.
* **Standard Deviation of $u_i$ ($\mathrm{SD}(u_i)$):** Spread of local unvaccinated exposure across neighborhoods (low $\mathrm{SD}$ indicates homogeneous local exposure; high $\mathrm{SD}$ indicates localized pockets).

### Observed Results

| Network | Vaccination Strategy | Mean of $u_i$ | $\mathrm{SD}(u_i)$ | Spatial Pattern |
| --- | --- | --- | --- | --- |
| Random | Random | $0.305$ | $0.085$ | Homogeneous local exposure |
| Random | Clustered | $0.301$ | $0.082$ | Homogeneous local exposure |
| Clustered | Random | $0.303$ | $0.077$ | Homogeneous local exposure |
| Clustered | Clustered | $0.300$ | $0.388$ | High local heterogeneity |

### Key Takeaways Across the Four Scenarios

* **Constant average exposure ($\mathbb{E}[u_i] \approx 0.300\text{–}0.305$):** Overall coverage stays comparable across all four scenarios, keeping average local unvaccinated share nearly unchanged.
* **Polarization under dual clustering ($\mathrm{SD}(u_i) = 0.388$):** While the first three scenarios stay tightly grouped ($\mathrm{SD}(u_i) = 0.077\text{–}0.085$), **Clustered network — clustered vaccination** jumps to $0.388$, creating a mix of heavily vaccinated neighborhoods ($u_i \approx 0$) and dense unvaccinated pockets ($u_i \approx 1$).
* **Initial risk & transmission pathways:** Baseline single-step risk starts low because most nodes initially have few or no infected neighbors, though **Clustered network — clustered vaccination** shows elevated local vulnerability when infections enter unvaccinated clusters.

---

## Summary & Limitations

* **Coverage vs. local structure (Notes 1 & 3):** Higher vaccination coverage $q$ reduces susceptible supply overall, while clustering of unvaccinated contacts creates localized pockets that aggregate coverage alone does not capture.
* **Homogeneous-mixing scope (Notes 2 & 4):** The homogeneous-mixing SIR model clarifies $R_e$, $q_c$, and curve flattening under uniform contact assumptions, whereas static single-snapshot network metrics in Note 3 describe structural exposure and immediate risk rather than full multi-step epidemic outcomes.
* **Model simplifications:** Compartmental and network assumptions omit incubation periods, behavioral adaptations, waning immunity, and multi-seed stochastic variability across runs.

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
