# Adoption review E4: closed-loop behaviour pilot (10 paired seeds; no pass/fail)

| model | forage: reached food | t reach ms (median among successes) | forage feedMs | eaten | onfood feedMs | onfood t first feed | threat escape | sham escape | threat − sham (paired seeds) | t escape ms (median among successes; 0 = already flying/jumping at onset) | heat: exited | t exit ms (median among successes) | in-heat ms | heat health | bitter feedMs | bitter eaten |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/10 [0.19, 0.81] | 5440 | 0 | 0 | 2200 | 20 | 2/10 [0.03, 0.56] | 1/10 [0.00, 0.45] | 1 only-threat, 0 only-sham (exact McNemar p 1.00) | 890 | 10/10 [0.69, 1.00] | 180 | 160 | 0.89 | 0 | 0 |
| refitv2_N1_r3_mu | 6/10 [0.26, 0.88] | 5240 | 140 | 19 | 2200 | 20 | 5/10 [0.19, 0.81] | 2/10 [0.03, 0.56] | 4 only-threat, 1 only-sham (exact McNemar p 0.38) | 840 | 10/10 [0.69, 1.00] | 440 | 750 | 0.49 | 0 | 0 |
| refitv2_none_mu | 9/10 [0.55, 1.00] | 1060 | 40 | 5 | 2240 | 20 | 9/10 [0.55, 1.00] | 5/10 [0.19, 0.81] | 4 only-threat, 0 only-sham (exact McNemar p 0.12) | 820 | 10/10 [0.69, 1.00] | 180 | 160 | 0.90 | 0 | 0 |

## Seed-paired comparison with intact (same starts and seeds): better / same / worse

| model | forage feedMs | onfood feedMs | heat in-heat ms (less is better) | bitter feedMs (less is better) | threat escape |
|---|---|---|---|---|---|
| refitv2_N1_r3_mu | 4 / 2 / 4 | 5 / 1 / 4 | 0 / 1 / 9 | 1 / 9 / 0 | 4 / 5 / 1 |
| refitv2_none_mu | 4 / 4 / 2 | 9 / 0 / 1 | 0 / 10 / 0 | 1 / 6 / 3 | 7 / 3 / 0 |

Behaviour mix (pooled % of simulated time over all runs per model; not a fraction of flies):

- intact: walking 25%, standing 24%, turning right 12%, feeding 12%, turning left 11%, walking backward 7%, proboscis extended 3%, flying 2%
- refitv2_N1_r3_mu: standing 27%, walking 24%, walking backward 16%, feeding 10%, grooming 6%, turning left 4%, flying 4%, dead 2%
- refitv2_none_mu: walking 22%, standing 18%, feeding 16%, flying 12%, turning left 11%, walking backward 7%, turning right 5%, landing 4%
