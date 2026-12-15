# Methods

The reasoning behind each method: what it measures, why its scales and thresholds were
chosen, earlier versions and diagnostic numbers. The code says *what* happens; these notes say
*why* (D18).

- [distance_specs.md](distance_specs.md): how a distance is a spec, and its config files
- [ball.md](ball.md): `ball`, the ball's trajectory alone (StratAlign 1.0's distance)
- [multi_agent.md](multi_agent.md): `multi_agent`, the ball and team shape
- [interaction.md](interaction.md): `interaction`, plus the ball carrier's surroundings
- [end_state.md](end_state.md): `end_state`, the ball, teams and carrier in the window's last 0.2 s
  ([end_state_development.md](end_state_development.md): every experiment behind it, and the findings along the way)
- [dtw_ablation.md](dtw_ablation.md): which feature groups make the best DTW distance, every
  config it ran ([dtw_ablation/](dtw_ablation)) and its result, `dtw_best`
- [play2vec.md](play2vec.md): `Play2VecDistance`, the learned baseline
- [features.md](features.md): the features the distances are composed of
- [possessions.md](possessions.md): how events are grouped into possessions, the rules' limitations, and how often each rule applies
- [attacking_direction.md](attacking_direction.md): how each team's attacking direction is found, and why situations are turned by a half-turn
- [mirror_invariance.md](mirror_invariance.md): why every distance treats a situation and its left-right mirror image as the same (D29)
- [gradient_boosting.md](gradient_boosting.md): the gradient-boosting classifier, the non-retrieval baseline
- [feature_index.md](feature_index.md): `FeatureIndex`, exact pruned search
- [clustered_index.md](clustered_index.md): `ClusteredFeatureIndex`, the same search skipping boxes of similar situations
- [prefix_signatures.md](prefix_signatures.md): `PrefixSignatureIndex`, the boxes ordered for queries that are only a prefix so far (D38)
- [precedent_search.md](precedent_search.md): `PrecedentSearch`, the live (P4-c) search
- [growing_search.md](growing_search.md): `GrowingSearch`, the same exact answer updated frame by frame as a possession grows (D37)
- [lower_bounds.md](lower_bounds.md) and [weighted_mean_bounds.md](weighted_mean_bounds.md): why the pruning bounds never exceed the distance
