# TEG-COR prior-art comparison

Required by Section 16.1 of the design document before any originality claim. Written December 2026, after the M8 benchmark.

## How this was done, and its limits

This is a focused review, not a systematic one. I ran web searches covering the five mechanisms in Section 1.2 of the design document and read the closest work. Seven papers were read in full text (arXiv HTML). Four were read only at abstract or index level, and are marked as such below. I did not search IEEE Xplore or Scopus directly, did not follow citation chains, and could not open one relevant paywalled paper (Scientific Reports 2026, s41598-026-35449-x). A publication needs a proper database search before it says that something "has not been done before". Read every "not found" below as "not found in the work reviewed here".

## Closest work

| Work | Grid and data | Layers used | Graph | Task | Fault vs attack | Localization | Explanation | Time-only or no-graph baseline |
|---|---|---|---|---|---|---|---|---|
| Hoque et al. 2026 [1] | IEEE 14 and 118-bus (simulated), a public paired cyber/physical dataset, real IEC-104 captures | Network, physical, IEC-104 commands | No (GCN only as a comparison) | Six-class attack classification, FDI detection | No | No | SHAP | Single-layer ablations; no time-only baseline |
| Sahu et al. 2021 [2] | Emulated testbed (Texas 2000-bus in PowerWorld, DNP3) | Network, Snort alerts, DNP3 commands, physical points | No | Attack-window detection | No | No | Feature ranking | Cyber-only and physical-only; no time-only baseline |
| Sen et al. 2022 [3] | Microgrid pilot, emulated attacks | Network, IDS alerts, process data | Knowledge graph, attack graph, Petri net | Multi-step attack correlation and next-step prediction | No | No | Attack path | None |
| Haghshenas et al. 2023 [4] | IEEE 118-bus, simulated | Physical only | Temporal GNN over buses and lines | Per-bus detection over time | No | Yes (bus) | None | Snapshot GNN only |
| Razani and Alirezapouri 2026 [5] (preprint) | MSU-ORNL relay testbed data | Relay measurements and logs (layers not separated) | Temporal graph attention over 4 relays | 37-class detection | Within the dataset's classes | Yes (relay) | None | LSTM and random forest; no graph-free version of the same model |
| Boyaci et al. 2021 [6] | IEEE 14, 118, 300-bus, simulated (pandapower) | Physical only | Chebyshev GCN | Stealthy FDI detection | No | No | Qualitative | Non-graph learners (MLP, CNN, RNN and others) |
| Boyaci et al. 2021 [7] (abstract only) | IEEE 14-bus and a modified IEEE 33-bus | Physical only | GNN | FDI detection and localization | No | Yes | Not known | Not known |
| Lin et al. 2018 [8] (abstract only) | IEEE 24, 30, 39 and 2736-bus | Network commands checked by power flow | No | Detecting harmful control commands | No | No | No | Not known |
| Ganjkhani et al. 2021, FALCON [9] (abstract only) | Distribution system (details not read) | Protection devices, communication, physical | Not known | Classify and locate faults, FDI and replay | Yes | Yes | Not known | Not known |
| Borges Hink et al. 2014 [10] (abstract only) | MSU-ORNL testbed (synchrophasors, relay logs) | Physical measurements and logs | No | Disturbance vs attack classification | Yes | No | No | Not known |
| Roy and Dey 2023 [11] (preprint) | Two-state linear model, simulated | Physical and actuation | No | Fault vs actuation attack | Yes (model-based) | No | No | None |
| Hong, Liu et al. 2014 [12] (abstract only) | Substation testbed | Host logs, GOOSE and SMV traffic | No (temporal and Petri-net models in the related thesis) | Substation intrusion detection | No | Substation level | No | Not known |

## Where each TEG-COR mechanism stands

**1. Cross-layer entity resolution (cyber event, device, bus or branch, physical event).** Partly prior art. Sahu et al. [2] fuse time-synchronized cyber and physical features. Sen et al. [3] map alerts to hosts and grid assets in a knowledge graph. Hong, Liu et al. [12] combine host and network evidence per substation. None of the work reviewed resolves each individual event to a feeder bus and uses that to decide what is linked. The difference is real but modest, and the benchmark does not show that it improves classification.

**2. Checking that physical responses match commands.** Prior art exists. Lin et al. [8] simulate the power flow of each command before it runs and flag harmful ones. TEG-COR checks the other direction after the fact: physical steps with no command, and commands with no physical response. That is a variation, not a new idea.

**3. Typed, causal, clock-aware temporal event graph.** Graph-based correlation is established. Sen et al. [3] use knowledge graphs, attack graphs and Petri nets for multi-step alert correlation. Temporal GNNs locate attacks over bus or relay graphs [4, 5]. Weighting each edge by the combined clock uncertainty of its two events was not found in the work reviewed. But TEG-COR's own benchmark found no classification benefit from the graph (Section 12.5). This is the mechanism with the weakest support.

**4. Separating faults, benign events and attacks.** Clear prior art. Borges Hink et al. [10] separated disturbances from attacks in 2014. FALCON [9] classifies and locates faults, FDI and replay in distribution systems with more than 98% reported accuracy. Roy and Dey [11] give a model-based test. TEG-COR adds a four-class target with a mixed class and harmless operating events, and shows that training on look-alike faults and attacks matters (A6: macro-F1 drops 0.082, interval 0.035 to 0.138). The ablation is the stronger contribution here, not the task.

**5. SHAP attributions paired with graph evidence paths.** SHAP alone is common [1]. Sen et al. [3] explain through attack paths. Pairing feature attributions with per-incident graph paths and a plain-language narrative was not found in the work reviewed. It is a presentation feature, and its usefulness to operators has not been tested.

## Where TEG-COR's evaluation differs

Stronger than the work reviewed:
- It compares against timestamp-only fusion and against the same pipeline without the graph. None of the papers reviewed compares a graph against a time-window-only grouping, so the value of correlation structure is usually assumed rather than measured.
- Splits are grouped by run, with bootstrap intervals over runs. Hoque et al. [1] show how much row-shuffled splits flatter results (macro-F1 0.96 shuffled vs 0.80 chronological).
- It reports clock errors, broken asset mappings and buses unseen in training (E5 to E7), which none of the papers reviewed tests.

Weaker than the work reviewed:
- All data is simulated by the same project that built the detector. Sahu et al. [2] and Hoque et al. [1] use emulated or real network traffic and real protocol stacks.
- The benchmark FDI is not stealthy. It biases one measurement, which violates the measurement model and is caught by residuals. Stealthy FDI that matches the measurement model [6, 7] defeated all of the detectors in Hoque et al. [1] (recall about 0.06). Experiment E10 ([E10_stealthy_fdi.md](E10_stealthy_fdi.md)) confirms the same on TEG-COR — a stealthy forgery passes the physical detector on every bus — and evaluates an authenticated-meter defence, but the benchmark classifier itself is still not hardened against stealthy FDI.
- The adaptive attacker is modelled only at the state-estimation level (E10.3: an attacker that routes a stealthy FDI around the authenticated meters), not as feature-space evasion of the ML classifier. Hoque et al. [1] report macro-F1 dropping to 0.34 under joint feature-space evasion, which TEG-COR has not been tested against.
- It covers one 33-bus feeder. Most of the graph work uses transmission systems of 14 to 300 buses.

## Consistency with published findings

- Fusing cyber and physical evidence beats either layer alone in Sahu et al. [2] and Hoque et al. [1], as in TEG-COR (cyber-only 0.430, physical-only 0.830, full 0.933 macro-F1). Sahu et al. also found physical-only features almost as good as fused ones for some models. TEG-COR's A2 (rules + physical, 0.917) is likewise close to the full system.
- That a graph adds little on top of good layer features is not contradicted by anything reviewed, because no reviewed paper ran that comparison.

## What can and cannot be claimed

Defensible, if stated as simulated, single-feeder results:
- A reproducible, leakage-controlled benchmark of cross-layer incident classification on the IEEE 33-bus feeder, including timestamp-only and no-graph baselines and robustness to clock errors, mapping errors and unseen buses.
- Negative result: in this setting, a typed, clock-aware event graph did not improve classification over timestamp-only grouping or the same model without the graph.
- Training on look-alike faults and attacks matters for telling them apart.
- A learned bus ranker that uses no bus names locates incidents on unseen buses (top bus correct in 96 to 100% of alerted incidents).

Also defensible (extension E10, [E10_stealthy_fdi.md](E10_stealthy_fdi.md)):
- That on this system a naive single-meter FDI is caught 100% of the time and a model-consistent stealthy FDI is caught 0% of the time, reproducing the published vulnerability [1, 6, 7] on the IEEE 33-bus feeder.
- That authenticating a random fraction of the meters and cross-checking them against the state estimate cuts the stealthy attack's success rate monotonically (91% to 18% at 30% coverage, 0% at full coverage), by a mix of detection and prevention.
- That an aware attacker who routes around the authenticated meters is far harder to stop (E10.3): still feasible on 66% of buses at 30% coverage, needing ~75% to converge, and always blocked by authenticating a target bus's own meter.

Not defensible:
- That the event graph improves detection or classification.
- That cross-layer fusion, fault-vs-attack separation, command-consistency checking or graph-based alert correlation are new. All have prior art [1-3, 8-11].
- That the benchmark classifier resists stealthy FDI (E10 shows it does not), that TEG-COR resists feature-space ML evasion (not tested), or any claim about real networks.

## Before publication

1. Run a database search (IEEE Xplore, Scopus, ACM DL) for the same terms, and follow citations of [1], [2], [3] and [9].
2. Read the full texts of [7], [8], [9], [10], [12] and the paywalled Scientific Reports 2026 paper on explainable disturbance and attack detection.
3. Consider adding a stealthy FDI scenario and an adaptive-attacker test, the two gaps the literature makes most visible.

## References

1. M. R. Hoque, S. Sharif, R. S. Kandezy, Y. Banad, "Interpretable Cyber-Physical Attack Detection in Smart Grids: A Leakage-Controlled Multi-Testbed Evaluation of Fusion, Robustness, and Observability Limits," arXiv:2611.10950, 2026. https://arxiv.org/abs/2611.10950
2. A. Sahu, Z. Mao, P. Wlazlo, H. Huang, K. Davis, A. Goulart, S. Zonouz, "Multi-Source Data Fusion for Cyberattack Detection in Power Systems," IEEE Access, 2021. arXiv:2101.06897. https://arxiv.org/abs/2101.06897
3. Ö. Sen, C. Eze, A. Ulbig, A. Monti, "On Holistic Multi-Step Cyberattack Detection via a Graph-based Correlation Approach," IEEE SmartGridComm, 2022. arXiv:2211.10971. https://arxiv.org/abs/2211.10971
4. S. H. Haghshenas, M. A. Hasnat, M. Naeini, "A Temporal Graph Neural Network for Cyber Attack Detection and Localization in Smart Grids," IEEE ISGT, 2023. arXiv:2212.03390. https://arxiv.org/abs/2212.03390
5. S. Razani, M. A. Alirezapouri, "PTMTD: A Topology-Aware Temporal-Graph Attention Network for Joint Cyber-Attack Detection and Relay-Level Localization in Power System Protection Networks," arXiv:2611.18184, 2026 (preprint; its abstract and full text report different numbers). https://arxiv.org/abs/2611.18184
6. O. Boyaci, A. Umunnakwe, A. Sahu, M. R. Narimani, M. Ismail, K. Davis, E. Serpedin, "Graph Neural Networks Based Detection of Stealth False Data Injection Attacks in Smart Grids," IEEE Systems Journal, 2021. arXiv:2104.02012. https://arxiv.org/abs/2104.02012
7. O. Boyaci et al., "Joint Detection and Localization of Stealth False Data Injection Attacks in Smart Grids Using Graph Neural Networks," IEEE Transactions on Smart Grid, 2021 (abstract only). https://ieeexplore.ieee.org/document/9559412/
8. H. Lin, A. Slagell, Z. Kalbarczyk, et al., "Runtime Semantic Security Analysis to Detect and Mitigate Control-Related Attacks in Power Grids," IEEE Transactions on Smart Grid, vol. 9, no. 1, 2018 (abstract only). https://www.iti.illinois.edu/credc/publications/runtime-semantic-security-analysis-detect-and-mitigate-control-related-attacks-power
9. M. Ganjkhani, M. Gilanifar, J. Giraldo, M. Parvania, "Integrated Cyber and Physical Anomaly Location and Classification in Power Distribution Systems," IEEE Transactions on Industrial Informatics, 2021, doi:10.1109/TII.2021.3065080 (abstract only). https://dblp.org/rec/journals/tii/GanjkhaniGGP21.html
10. R. C. Borges Hink, J. M. Beaver, M. A. Buckner, T. Morris, U. Adhikari, S. Pan, "Machine Learning for Power System Disturbance and Cyber-attack Discrimination," 7th International Symposium on Resilient Control Systems, 2014 (abstract only). https://www.osti.gov/biblio/1154827
11. T. Roy, S. Dey, "On Distinguishability of Anomalies as Physical Faults or Actuation Cyberattacks," arXiv:2311.09342, 2023 (preprint). https://arxiv.org/abs/2311.09342
12. J. Hong, C.-C. Liu, et al., "Integrated Anomaly Detection for Cyber Security of the Substations," IEEE Transactions on Smart Grid, 2014 (abstract only). https://ieeexplore.ieee.org/document/6786500
