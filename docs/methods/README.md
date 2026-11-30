# Methods

The reasoning behind each method: what it measures, why its scales and thresholds were
chosen, earlier versions and diagnostic numbers. The code says *what* happens; these notes say
*why* (D18).

- [multi_agent.md](multi_agent.md): `MultiAgentDistance`
- [interaction.md](interaction.md): `InteractionAwareDistance`
- [end_state.md](end_state.md): `EndStateDistance`, the ball, teams and carrier in the window's last 0.2 s
  ([end_state_development.md](end_state_development.md): every experiment behind it, and the findings along the way)
- [outcome_aware.md](outcome_aware.md): `OutcomeAwareDistance`, the end state plus the outcomes a model fitted on the other matches predicts
  ([outcome_aware_development.md](outcome_aware_development.md): every experiment behind it, and how much room is left above `end_state`)
- [play2vec.md](play2vec.md): `Play2VecDistance`, the learned baseline
- [mirror_invariance.md](mirror_invariance.md): why every distance treats a situation and its left-right mirror image as the same (D29)
- [gradient_boosting.md](gradient_boosting.md): the gradient-boosting classifier, the non-retrieval baseline
- [feature_index.md](feature_index.md): `FeatureIndex`, exact pruned search
- [clustered_index.md](clustered_index.md): `ClusteredFeatureIndex`, the same search skipping boxes of similar situations
- [precedent_search.md](precedent_search.md): `PrecedentSearch`, the live (P4-c) search
- [lower_bounds.md](lower_bounds.md) and [weighted_mean_bounds.md](weighted_mean_bounds.md): why the pruning bounds never exceed the distance
