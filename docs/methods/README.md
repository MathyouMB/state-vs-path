# Methods

The reasoning behind each method: what it measures, why its scales and thresholds were
chosen, earlier versions and diagnostic numbers. The code says *what* happens; these notes say
*why* (D18).

- [multi_agent.md](multi_agent.md): `MultiAgentDistance`
- [interaction.md](interaction.md): `InteractionAwareDistance`
- [end_state.md](end_state.md): `EndStateDistance`, the ball, teams and carrier in the window's last 0.2 s
  ([end_state_development.md](end_state_development.md): every experiment behind it, and the findings along the way)
- [state_versus_path.md](state_versus_path.md): the state-versus-path grid, ball / multi-agent / interaction at four temporal settings on the development matches (D47), and the check of the 1 s / 0.2 s plateau
- [play2vec.md](play2vec.md): `Play2VecDistance`, the learned baseline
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
