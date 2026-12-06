import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
T = json.load(open(os.path.join(ROOT, "results", "tables.json"))); M, S = T["means"], T["sds"]
F = os.path.join(ROOT, "results", "figures") + os.sep
HYB = ["FLO-QSNN", "APO-QSNN", "SSMO-QSNN"]
pc = lambda m, k: f"{M[m][k]*100:.2f}"
ps = lambda m, k: f"{M[m][k]*100:.2f} ± {S[m][k]*100:.2f}%"
best = max(HYB, key=lambda m: M[m]["F1"]); worst = min(HYB, key=lambda m: M[m]["F1"])
order = sorted(HYB, key=lambda m: -M[m]["F1"])
classical_best = max(["MLP", "SVM-RBF", "Random Forest"], key=lambda m: M[m]["F1"])
gap = (M[classical_best]["F1"] - M[best]["F1"]) * 100
rs_gain = (M[best]["F1"] - M["RS-QSNN"]["F1"]) * 100
fr_stat, fr_p = T["t5_friedman"]; sig = float(fr_p) < 0.05
sd_best_acc = min(HYB, key=lambda m: S[m]["Accuracy"])
cost = {r[0]: r for r in T["cost"]}
low_spk = min(HYB, key=lambda m: float(cost[m][4]))
pcf = T["perclass"]
hard = sorted(range(19), key=lambda i: sum(pcf[m][i] for m in HYB))[:3]
CL = [r[0] for r in T["t1"]["classes"]]
hard_names = ", ".join(CL[i] for i in hard)
ct = T["cramer_top"]
import numpy as np
med = {m: float(np.median(T["f1runs"][m])) * 100 for m in T["f1runs"]}
beat = [m for m in HYB if M[m]["F1"] > M["RS-QSNN"]["F1"]]
notbeat = [m for m in HYB if m not in beat]
apo_runs = T["f1runs"]["APO-QSNN"]; apo_bad = int(np.argmin(apo_runs)); apo_min = min(apo_runs) * 100
others = sorted(apo_runs)[1:]; apo_rng = f"{min(others)*100:.1f}–{max(others)*100:.1f}%"
beat_txt = " and ".join(beat)

B = []
add = lambda t, **k: B.append(dict(t=t, **k))
add("title", text="An Explainable Expert-System Approach to Soybean Disease Diagnosis Using FLO-, APO- and SSMO-Driven Quantum Spiking Neural Networks")
add("meta", text="Author Name¹, Author Name²  |  ¹Affiliation, City, Country  |  Corresponding author: email")
add("meta", text="*Target journal: Artificial Intelligence in Agriculture (KeAi / Elsevier)*")

add("h1", text="Abstract")
add("p", text=(f"Rapid and reliable diagnosis of soybean diseases from field observations is a core requirement of agricultural expert systems. "
  f"This study couples a quantum-inspired spiking neural network (QSNN) with three recent bio-inspired metaheuristics — Frilled Lizard Optimization (FLO), "
  f"the Artificial Protozoa Optimizer (APO) and the Sooty Shearwater Migration Optimizer (SSMO) — which tune six QSNN hyper-parameters under an identical evaluation budget. "
  f"Using the original UCI Soybean (Large) database (683 cases, 35 nominal symptoms, 19 disease/injury classes, 2,337 missing cells) and a nested protocol of ten stratified 70/30 splits, "
  f"the three hybrids reached test macro-F1 scores of {ps('FLO-QSNN','F1')} (FLO-QSNN), {ps('APO-QSNN','F1')} (APO-QSNN) and {ps('SSMO-QSNN','F1')} (SSMO-QSNN), "
  f"with accuracies of {pc('FLO-QSNN','Accuracy')}%, {pc('APO-QSNN','Accuracy')}% and {pc('SSMO-QSNN','Accuracy')}% and macro-AUC above {min(M[m]['AUC'] for m in HYB)*100:.1f}%. "
  f"{beat_txt} outperformed random search with the same budget (by up to {rs_gain:.2f} macro-F1 points); APO-QSNN was competitive in nine of ten runs (median macro-F1 {med['APO-QSNN']:.2f}%) but failed in one run after selecting the learning-rate upper bound. "
  f"A Friedman test across the QSNN variants gave χ² = {fr_stat} (p = {fr_p}), {'indicating significant' if sig else 'indicating no statistically significant'} differences after Holm correction. "
  f"{best} gave the best mean macro-F1, and {low_spk} needed the fewest hidden spikes per sample, a proxy for energy on neuromorphic hardware. "
  f"The results show that metaheuristic-tuned QSNNs are a competitive, event-driven alternative for knowledge-based crop-disease diagnosis."))
add("p", text="**Keywords:** soybean disease diagnosis; quantum spiking neural network; Frilled Lizard Optimization; Artificial Protozoa Optimizer; Sooty Shearwater Migration Optimizer; expert systems; neuromorphic computing")

add("h1", text="1. Introduction")
add("p", text="Soybean is one of the most important protein and oil crops worldwide, and yield losses caused by fungal, bacterial, nematode and chemical-injury disorders remain substantial. In many production regions diagnosis still relies on extension specialists who interpret visible symptoms — leaf spots, stem cankers, root rot, seed discoloration — together with field history and weather. Agricultural expert systems aim to capture this knowledge and make it available at the point of decision; their value depends on accurate, robust inference from incomplete, categorical symptom descriptions. [Add 3–5 recent references on soybean disease losses and AI-based diagnosis.]")
add("p", text="Spiking neural networks (SNNs) process information as sparse binary events and can run on low-power neuromorphic hardware, which makes them attractive for edge devices in the field. Quantum-inspired neurons, whose activation follows the Born-rule probability of a rotated qubit, add a bounded, periodic non-linearity that can improve representational capacity at a similar parameter count. However, QSNNs are sensitive to their hyper-parameters — membrane leak, firing threshold, number of time steps, hidden size and optimiser settings — and manual tuning is costly. [Add references on SNNs, surrogate-gradient learning and quantum-inspired neural networks.]")
add("p", text="Population-based metaheuristics offer derivative-free search over such mixed hyper-parameter spaces. Three recently proposed bio-inspired optimisers have not yet been assessed for neuromorphic model design in agriculture: Frilled Lizard Optimization (FLO), which alternates a hunting move toward better solutions with a shrinking tree-retreat local search; the Artificial Protozoa Optimizer (APO), which models autotrophic and heterotrophic foraging together with dormancy and reproduction; and the Sooty Shearwater Migration Optimizer (SSMO), which models long-distance migration, dynamic soaring and pursuit diving.")
add("p", text="The contributions of this work are: (i) a quantum-inspired spiking classifier for categorical, partly missing symptom data; (ii) three hybrid frameworks, FLO-QSNN, APO-QSNN and SSMO-QSNN, compared under an identical evaluation budget against random search, an untuned QSNN and three classical learners; (iii) a nested ten-split protocol with non-parametric significance testing; and (iv) an analysis of convergence, population diversity, class-level behaviour and spike-based energy cost relevant to deployment in field expert systems.")

add("h1", text="2. Materials and Methods")
add("h2", text="2.1 Dataset")
add("p", text=f"The original Soybean (Large) database of Michalski and Chilausky (UCI Machine Learning Repository) was used without synthetic augmentation. The training (307 cases) and test (376 cases) files were merged into a single set of 683 cases, which was then re-split as described in Section 2.5. Each case is described by 35 nominal attributes covering environmental conditions (date, precipitation, temperature, hail, crop history), plant-level and leaf symptoms, stem and fruit symptoms, seed condition and roots. Table 1 summarises the data and Figure 1 shows the class distribution.")
add("table", caption="**Table 1.** Characteristics of the Soybean (Large) dataset used in this study.", header=["Property", "Value"],
    rows=T["t1"]["summary"], widths=[.35, .65], size=19)
add("fig", path=F + "fig01_class_distribution.png", caption=f"**Figure 1.** Class distribution of the 683 cases across 19 disease and injury classes. The imbalance ratio is {T['t1']['summary'][7][1]}.")
add("p", text="Missing values are not random in this dataset: whole symptom groups are absent for some disorders (for example, seed and fruit attributes for several root diseases). Figure 2 shows the missing-value rate per attribute. Rather than imputing, the missing state was encoded as an explicit category so that the absence of an observation can itself carry diagnostic information.")
add("fig", path=F + "fig02_missing_values.png", caption="**Figure 2.** Percentage of missing values per attribute, sorted in descending order.")
add("p", text=f"Attribute relevance was examined with Cramér's V between each attribute and the disease class (Figure 3). The most associated attributes were {ct[0][0]} (V = {ct[0][1]}), {ct[1][0]} (V = {ct[1][1]}), {ct[2][0]} (V = {ct[2][1]}) and {ct[3][0]} (V = {ct[3][1]}). These agree with agronomic knowledge of the diagnostic signs of stem, root and leaf diseases, which supports the explainability of the expert system.")
add("fig", path=F + "fig03_cramers_v.png", caption="**Figure 3.** The 20 attributes most associated with the disease class (Cramér's V).")

add("h2", text="2.2 Pre-processing")
add("p", text="Every nominal attribute was one-hot encoded, with an additional indicator for the missing level, and columns that were never observed were dropped. This gave a binary input vector of 133 dimensions. No scaling was needed. Each split was stratified by class, so all 19 classes appear in every training and test partition.")

add("h2", text="2.3 Quantum-inspired spiking neural network")
add("p", text="The QSNN (Figure 4) has a rate-coding input stage, a quantum spiking hidden layer of N_h neurons, and a leaky integrate-and-fire (LIF) readout of 19 neurons, simulated over T discrete time steps. At each step the binary input x is converted to Bernoulli spike trains x_t with firing probability 0.9·x during training; the expected value is used at inference. Each hidden neuron j is treated as a qubit rotated by RY(2φ_j), and its input current is the probability of measuring the state |1⟩:")
add("eq", text="φ_j(t) = Σ_i θ_ij x_i(t) + b_j + γ_j U_j(t−1),        I_j(t) = sin²(φ_j(t))                (1)")
add("p", text="Here θ are rotation angles, b_j is a bias and γ_j is a learnable phase that feeds the previous membrane state back to produce interference. The current drives an LIF membrane with leak β, firing threshold V_th and soft reset:")
add("eq", text="U_j(t) = β U_j(t−1) + I_j(t) − V_th S_j(t−1),        S_j(t) = H(U_j(t) − V_th)                (2)")
add("p", text="The readout layer integrates W·S(t) with the same LIF dynamics, and the class score is the time-averaged output membrane potential. Training minimises the cross-entropy loss with Adam. The gradient of the Heaviside function H is replaced by the fast-sigmoid surrogate ∂S/∂U ≈ 1/(1 + 10|U − V_th|)². Note that the quantum neurons are simulated classically, a quantum-inspired formulation that can be executed on standard or neuromorphic hardware.")
add("fig", path=F + "fig04_framework.png", caption="**Figure 4.** The proposed framework: data encoding, the quantum spiking classifier, and the metaheuristic hyper-parameter tuning loop.")

add("h2", text="2.4 Metaheuristic hyper-parameter optimisation")
add("p", text="Each optimiser searches the six-dimensional space in Table 2. Integer parameters are rounded and learning rate and weight decay are searched on a log₁₀ scale. Fitness is minimised and defined as (1 − macro-F1) + 0.1 × cross-entropy on an inner validation split. The cross-entropy term breaks ties between configurations whose F1 values coincide on a small validation set.")
add("p", text="**FLO.** In the hunting phase, member X_i moves toward a randomly chosen better member SP: X_i' = X_i + r ⊙ (SP − I·X_i), with I ∈ {1, 2}. In the retreat phase it performs a local move whose radius shrinks over iterations: X_i' = X_i + (1 − 2r) ⊙ (ub − lb)/t. A new position is kept only if it improves fitness (greedy selection), and both phases consume evaluations.")
add("p", text="**APO.** At each iteration a random fraction pf ≤ pf_max of the protozoa enter dormancy (random re-initialisation) or reproduction (a perturbation masked by a random mapping vector M_r). The remainder forage. Autotrophs move relative to a random member and a fitness-weighted neighbour difference, X_i' = X_i + f (X_j − X_i + w_a (X_{i−1} − X_{i+1})) ⊙ M_f. Heterotrophs move toward a nearby point X_near = (1 ± r(1 − t/t_max)) X_i. Here f = r(1 + cos(πt/t_max)), and the autotroph probability is ½(1 + cos(πt/t_max)).")
add("p", text="**SSMO.** With a probability that decreases linearly, birds migrate toward the flock leader X*. This combines an attraction term r ⊙ (X* − X_i), a dynamic-soaring term S_A sin(2πr) ⊙ (X* − X_i) with S_A = C_f(1 − t/t_max), and a Lévy-flight step (β = 1.5) scaled by the search range. Otherwise birds perform a pursuit dive along a logarithmic spiral around the leader: X_i' = X* + |X* − X_i| ⊙ e^{bl} cos(2πl), with l ∈ U(−1, 1). [Authors: confirm these update rules against the original SSMO publication and adjust the equations if needed.]")
add("table", caption="**Table 2.** QSNN hyper-parameter search space and experimental settings.", header=["Hyper-parameter", "Search range", "Default (untuned) QSNN"],
    rows=T["t2"], widths=[.40, .30, .30], size=19)
add("table", caption="**Table 2 (continued).** Optimiser and protocol settings.", header=["Setting", "Value"], rows=T["t2b"], widths=[.28, .72], size=19)

add("h2", text="2.5 Experimental protocol and evaluation")
add("p", text="A nested design was used to avoid optimistic bias. In each of ten independent runs, the data were split 70/30 into outer training and test sets, stratified and using a different seed per run. Each optimiser then tuned the QSNN on a further 75/25 split of the outer training set with a budget of 60 fitness evaluations (population 10). The best configuration was retrained on the full outer training set and evaluated once on the untouched outer test set. The comparison methods were: random search (RS-QSNN) with the same budget; an untuned QSNN with the defaults in Table 2; a multilayer perceptron (one hidden layer of 64 units); an RBF-kernel SVM; and a 300-tree random forest. All methods used identical splits. The metrics were accuracy, macro precision, macro recall, macro-F1, Cohen's κ, Matthews correlation coefficient (MCC) and one-vs-rest macro-AUC. QSNN variants were compared with the Friedman test on macro-F1, followed by pairwise Wilcoxon signed-rank tests with Holm correction (α = 0.05). Energy was approximated by the mean number of hidden-layer spikes per sample and the resulting synaptic operations. Experiments ran on a CPU in PyTorch and scikit-learn.")

add("h1", text="3. Results")
add("h2", text="3.1 Optimisation behaviour")
add("p", text="Figure 5 shows the best fitness against the number of evaluations, averaged over the ten runs. All three metaheuristics improved steadily on their initial populations; their final validation fitness was close to that of random search, whose advantage on the validation split did not carry over to the test sets (Section 3.3). Figure 6 shows how population diversity decreased over iterations, revealing each optimiser's balance between exploration and exploitation.")
add("fig", path=F + "fig05_convergence.png", caption="**Figure 5.** Convergence of the best fitness (log scale) for FLO, APO, SSMO and random search; mean ± SD over 10 runs.")
add("fig", path=F + "fig06_diversity.png", caption="**Figure 6.** Population diversity (mean normalised distance to the centroid) per iteration.")

add("h2", text="3.2 Optimised QSNN configurations")
add("p", text="Table 3 reports the hyper-parameters selected by each optimiser and Figure 7 shows their spread across runs. The wide spread indicates a flat optimum: several combinations of hidden size, threshold and number of time steps reach similar validation fitness, which is typical for spiking models where threshold and leak can compensate for each other.")
add("table", caption="**Table 3.** Optimised hyper-parameters (mean ± SD over 10 runs; geometric mean for learning rate and weight decay), best validation fitness and tuning time.",
    header=["Model", "N_h", "T", "V_th", "β", "lr", "wd", "Best fitness", "Tuning time (s)"], rows=T["t3"],
    widths=[.15, .11, .09, .12, .12, .09, .09, .11, .12], size=17)
add("fig", path=F + "fig07_hyperparameters.png", caption="**Figure 7.** Distribution of the optimised hyper-parameters over 10 runs (dots: runs; bars: means). Each axis spans the full search range.")

add("h2", text="3.3 Classification performance")
add("p", text=(f"Table 4 lists test performance. In mean macro-F1 the hybrids ranked {order[0]} ({ps(order[0],'F1')}), {order[1]} ({ps(order[1],'F1')}) and {order[2]} ({ps(order[2],'F1')}). "
  f"{beat_txt} outperformed random search ({ps('RS-QSNN','F1')}), and {sd_best_acc} had the smallest run-to-run variation in accuracy. "
  f"APO-QSNN's mean is pulled down by run {apo_bad+1}: there the optimiser chose a learning rate at the upper bound of the search range with the strongest leak (β = 0.5), and after retraining on the full outer-training set the model reached only {apo_min:.1f}% macro-F1. In the other nine runs it scored {apo_rng} (median {med['APO-QSNN']:.2f}%; medians: FLO {med['FLO-QSNN']:.2f}%, SSMO {med['SSMO-QSNN']:.2f}%). "
  f"The untuned QSNN reached {ps('Default-QSNN','F1')}. The best classical learner, {classical_best}, reached {ps(classical_best,'F1')}, {abs(gap):.2f} points {'above' if gap > 0 else 'below'} the best hybrid. "
  f"Figures 8 and 9 show the distributions of accuracy and macro-F1 across runs."))
add("table", caption="**Table 4.** Test-set performance (%; mean ± SD over 10 independent runs).",
    header=["Model", "Accuracy", "Precision", "Recall", "Macro-F1", "Kappa", "MCC", "AUC"], rows=T["t4"],
    widths=[.16, .12, .12, .12, .12, .12, .12, .12], size=17,
    note="Precision, recall, F1 and AUC are macro-averaged over the 19 classes.")
add("fig", path=F + "fig08_accuracy_boxplot.png", caption="**Figure 8.** Test accuracy over 10 runs for the three hybrids, the QSNN controls and the classical learners.")
add("fig", path=F + "fig09_f1_boxplot.png", caption="**Figure 9.** Test macro-F1 over 10 runs.")

add("h2", text="3.4 Class-level analysis")
add("p", text=f"The pooled confusion matrices (Figure 10) and per-class F1 scores (Figure 11) show that most disorders are recognised almost perfectly. Errors concentrate in a few classes, the hardest being {hard_names}. These either have very few cases or share symptoms with other leaf-spot diseases. The micro-averaged ROC curves (Figure 12) confirm a high level of separability for all three hybrids.")
add("fig", path=F + "fig10_confusion_matrices.png", caption="**Figure 10.** Row-normalised confusion matrices pooled over the 10 test sets (class numbers are listed in the key panel).")
add("fig", path=F + "fig11_per_class_f1.png", caption="**Figure 11.** Per-class F1-score of the three hybrids (mean of 10 runs).")
add("fig", path=F + "fig12_roc.png", caption="**Figure 12.** Micro-averaged ROC curves pooled over runs (left) and a zoom into the low-false-positive region (right).")

add("h2", text="3.5 Training dynamics and spiking activity")
add("p", text="The final models converged smoothly within 30 epochs (Figure 13); training loss fell well below test loss, indicating mild overfitting that weight decay keeps in check. Figure 14 shows hidden-layer spike rasters and firing-rate histograms. Activity is sparse and heterogeneous: many neurons stay silent and a subset fires selectively, the regime that favours energy-efficient neuromorphic deployment.")
add("fig", path=F + "fig13_learning_curves.png", caption="**Figure 13.** Training and test loss (left, log scale) and test accuracy (right) of the final models; mean over 10 runs.")
add("fig", path=F + "fig14_spike_activity.png", caption="**Figure 14.** Hidden-layer spike rasters for the first ten test samples (top) and firing-rate distributions (bottom); run 1.")

add("h2", text="3.6 Statistical significance and computational cost")
add("p", text=(f"The Friedman test over the five QSNN variants gave χ² = {fr_stat}, p = {fr_p} (Table 5). "
  + ("At least one variant differed significantly; the Holm-corrected pairwise tests identify which pairs differ." if sig else
     "No pairwise difference remained significant after Holm correction, so the three optimisers perform comparably within run-to-run variance.")
  + f" Table 5 and Figure 15 report cost. {low_spk} produced the fewest hidden spikes per sample ({cost[low_spk][4]}), whereas tuning time was similar across optimisers because the budget of evaluations was fixed."))
add("table", caption="**Table 5a.** Friedman test and mean ranks on macro-F1 (rank 1 = best).",
    header=["Model", "Mean rank"], rows=T["t5_rank"] + [["Friedman χ² (p-value)", f"{fr_stat} ({fr_p})"]], widths=[.6, .4], size=19)
add("table", caption="**Table 5b.** Pairwise Wilcoxon signed-rank tests on macro-F1 with Holm correction.",
    header=["Comparison", "Mean ΔF1 (pts)", "p (raw)", "p (Holm)", "Significant"], rows=T["t5_pairs"], widths=[.36, .16, .16, .16, .16], size=18)
add("table", caption="**Table 5c.** Computational and energy-proxy cost (mean over 10 runs).",
    header=["Model", "Tuning (s)", "Final training (s)", "Inference (ms/sample)", "Hidden spikes/sample", "SynOps/sample"], rows=T["cost"],
    widths=[.2, .14, .16, .17, .17, .16], size=18)
add("fig", path=F + "fig15_cost.png", caption="**Figure 15.** Tuning time, hidden spikes per sample (energy proxy) and inference time (mean ± SD).")

add("h1", text="4. Discussion")
add("p", text=(f"All three bio-inspired optimisers produced QSNN classifiers that diagnose the 19 soybean disorders with median macro-F1 of {min(med[m] for m in HYB):.1f}–{max(med[m] for m in HYB):.1f}% from symptom descriptions, even though about a fifth of the cases have missing values. "
  f"{beat_txt} generalised better than random search with the same budget, which shows that guided search moves help in this landscape, where many configurations reach high validation fitness but generalise unevenly. "
  f"APO-QSNN's single failure shows the main risk of the approach: a configuration at the edge of the learning-rate range can score well on the small inner validation split yet become unstable when retrained on more data. Narrowing the learning-rate bound, or scoring candidates over several inner folds or seeds, would reduce this risk. "
  f"The small differences among the three hybrids, and the lack of a significant Friedman result{'' if not sig else ' for some pairs'}, suggest that once the budget is adequate the choice of optimiser matters less than having a sound fitness definition and identical training settings for tuning and final training. "
  f"In preliminary trials, tuning with a shorter schedule and then retraining longer allowed large learning rates that diverged in the final model; aligning the two stages removed this failure mode."))
add("p", text=f"The untuned QSNN was already strong ({ps('Default-QSNN','F1')}) because its defaults follow common SNN practice, so the benefit of tuning on this dataset lies mainly in automating configuration without prior expertise, not in a large accuracy gain. SSMO-QSNN was the only hybrid whose mean exceeded the untuned model. In new crops or sensors, where no good defaults exist, the automated search is more valuable.")
add("p", text=(f"Compared with classical learners, the best hybrid was within {abs(gap):.2f} macro-F1 points of {classical_best}. The QSNN's value therefore lies in its event-driven, sparse computation rather than in a large accuracy gain on this small tabular task. "
  f"The sparse firing in Figure 14 and the low spike counts in Table 5c suggest that a QSNN expert system could run on battery-powered neuromorphic devices in the field, where a kernel machine or random forest would not benefit from event-driven hardware. "
  f"Explainability follows from the attribute associations (Figure 3), which match agronomic diagnostic signs, and from the confusion structure (Figure 10), which groups errors among diseases with similar symptoms."))
add("p", text="This study has limitations. The dataset is small and imbalanced, and four classes have 8–16 cases, so the per-class estimates for those classes are uncertain. The quantum neurons are simulated classically, so no quantum hardware advantage is claimed. The SSMO update rules were implemented from the bird's described behaviours and should be checked against the original publication. Energy is estimated from spike counts rather than measured on neuromorphic hardware. Future work should validate the approach on larger, image-and-symptom multimodal soybean datasets, deploy it on neuromorphic platforms such as Loihi or SpiNNaker, and add per-case symptom attribution (for example, spike-based SHAP) for farmer-facing explanations.")

add("h1", text="5. Conclusion")
add("p", text=f"This paper presented FLO-QSNN, APO-QSNN and SSMO-QSNN, three metaheuristic-tuned quantum-inspired spiking neural networks for soybean disease diagnosis in agricultural expert systems. On the original UCI Soybean (Large) data with a nested ten-split protocol, the three hybrids reached median macro-F1 of {min(med[m] for m in HYB):.1f}–{max(med[m] for m in HYB):.1f}% and macro-AUC above {min(M[m]['AUC'] for m in HYB)*100:.1f}%, produced sparse spiking activity suited to low-power field deployment. {best} gave the highest mean macro-F1 and {low_spk} the lowest spike cost. These results support bio-inspired optimisation of neuromorphic classifiers as a practical route to accurate and energy-aware AI decision support in agriculture.")

add("h1", text="Data and code availability")
add("p", text="The Soybean (Large) dataset is publicly available from the UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/90/soybean+large). The code for the QSNN, the optimisers and the experiments is available from the authors on request. [Add a repository link.]")
add("h1", text="References")
for r in ["Michalski, R.S., Chilausky, R.L., 1980. Learning by being told and learning from examples: an experimental comparison of the two methods of knowledge acquisition in the context of developing an expert system for soybean disease diagnosis. International Journal of Policy Analysis and Information Systems 4(2), 125–161.",
          "Abu Falahah, I., Al-Baik, O., Alomari, S., Bektemyssova, G., Gochhait, S., Leonova, I., Malik, O.P., Werner, F., Dehghani, M., 2024. Frilled lizard optimization: a novel bio-inspired optimizer for solving engineering applications. Computers, Materials & Continua 79(3), 3631–3678.",
          "Wang, X., Snášel, V., Mirjalili, S., Pan, J.-S., Kong, L., Shehadeh, H.A., 2024. Artificial Protozoa Optimizer (APO): a novel bio-inspired metaheuristic algorithm for engineering optimization. Knowledge-Based Systems 295, 111737.",
          "[SSMO original publication — add full citation.]",
          "Neftci, E.O., Mostafa, H., Zenke, F., 2019. Surrogate gradient learning in spiking neural networks. IEEE Signal Processing Magazine 36(6), 51–63.",
          "Dua, D., Graff, C., 2019. UCI Machine Learning Repository. University of California, Irvine, School of Information and Computer Sciences.",
          "[Add further references cited in the Introduction and Discussion.]"]:
    add("ref", text=r)
json.dump(B, open(os.path.join(ROOT, "manuscript", "content.json"), "w"), indent=0, ensure_ascii=False)
print(len(B), "blocks; best", best, "low spikes", low_spk, "gap", gap)
