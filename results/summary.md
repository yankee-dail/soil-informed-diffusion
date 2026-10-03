## Block-mean RMSE (standardised units; mean ± SD over realisations)

| method | G1_terrain_driven (n=5) | G2_mixed (n=5) | G3_null (n=5) | G4_flow_routed (n=5) | G5_directional_long (n=5) |
|---|---|---|---|---|---|
| OK | 1.020 ± 0.018 | 0.807 ± 0.028 | 0.682 ± 0.033 | 0.901 ± 0.046 | 0.787 ± 0.062 |
| RK_TWI | 0.341 ± 0.019 | 0.452 ± 0.030 | 0.694 ± 0.026 | 0.908 ± 0.045 | 0.795 ± 0.059 |
| RF_TWI | 0.384 ± 0.005 | 0.649 ± 0.053 | 0.839 ± 0.042 | 0.946 ± 0.062 | 0.851 ± 0.091 |
| IDW | 1.033 ± 0.025 | 0.817 ± 0.032 | 0.724 ± 0.040 | 0.902 ± 0.041 | 0.801 ± 0.060 |
| GNN_dist | 0.360 ± 0.016 | 0.487 ± 0.043 | 0.729 ± 0.029 | 0.921 ± 0.058 | 0.802 ± 0.063 |
| GNN_tw | 0.366 ± 0.016 | 0.488 ± 0.047 | 0.736 ± 0.026 | 0.922 ± 0.055 | 0.824 ± 0.049 |
| GNN_rev | 0.368 ± 0.020 | 0.496 ± 0.049 | 0.741 ± 0.035 | 0.949 ± 0.083 | 0.807 ± 0.057 |

## Paired comparisons (negative difference = first method better); permutation test over 40 blocks

| comparison | scenario | mean ΔRMSE | p (perm., 10k) | realisations won |
|---|---|---|---|---|
| GNN_tw − GNN_dist | G1_terrain_driven | +0.006 | 0.0018 | 0/5 |
| GNN_tw − GNN_dist | G2_mixed | +0.001 | 0.6898 | 2/5 |
| GNN_tw − GNN_dist | G3_null | +0.007 | 0.1371 | 3/5 |
| GNN_tw − GNN_dist | G4_flow_routed | +0.001 | 0.9417 | 2/5 |
| GNN_tw − GNN_dist | G5_directional_long | +0.022 | 0.0002 | 0/5 |
| GNN_tw − GNN_rev | G1_terrain_driven | -0.002 | 0.5580 | 2/5 |
| GNN_tw − GNN_rev | G2_mixed | -0.008 | 0.0954 | 3/5 |
| GNN_tw − GNN_rev | G3_null | -0.006 | 0.3422 | 3/5 |
| GNN_tw − GNN_rev | G4_flow_routed | -0.028 | 0.0090 | 4/5 |
| GNN_tw − GNN_rev | G5_directional_long | +0.017 | 0.0509 | 0/5 |
| GNN_tw − RK_TWI | G1_terrain_driven | +0.026 | 0.0001 | 0/5 |
| GNN_tw − RK_TWI | G2_mixed | +0.036 | 0.0001 | 0/5 |
| GNN_tw − RK_TWI | G3_null | +0.042 | 0.0001 | 0/5 |
| GNN_tw − RK_TWI | G4_flow_routed | +0.014 | 0.2231 | 1/5 |
| GNN_tw − RK_TWI | G5_directional_long | +0.029 | 0.0103 | 0/5 |
| GNN_tw − OK | G1_terrain_driven | -0.654 | 0.0001 | 5/5 |
| GNN_tw − OK | G2_mixed | -0.318 | 0.0001 | 5/5 |
| GNN_tw − OK | G3_null | +0.054 | 0.0001 | 0/5 |
| GNN_tw − OK | G4_flow_routed | +0.021 | 0.0595 | 0/5 |
| GNN_tw − OK | G5_directional_long | +0.037 | 0.0003 | 0/5 |
| RK_TWI − OK | G1_terrain_driven | -0.679 | 0.0001 | 5/5 |
| RK_TWI − OK | G2_mixed | -0.355 | 0.0001 | 5/5 |
| RK_TWI − OK | G3_null | +0.012 | 0.0001 | 0/5 |
| RK_TWI − OK | G4_flow_routed | +0.007 | 0.0005 | 0/5 |
| RK_TWI − OK | G5_directional_long | +0.008 | 0.0013 | 0/5 |

## Stratification by block slope (tercile within each realisation); mean ΔRMSE

| scenario | tercile | GNN_tw − GNN_dist | GNN_tw − RK_TWI |
|---|---|---|---|
| G1_terrain_driven | flat | +0.006 | +0.028 |
| G1_terrain_driven | mid | +0.006 | +0.023 |
| G1_terrain_driven | steep | +0.007 | +0.027 |
| G2_mixed | flat | +0.004 | +0.043 |
| G2_mixed | mid | +0.005 | +0.040 |
| G2_mixed | steep | -0.001 | +0.034 |
| G3_null | flat | +0.010 | +0.050 |
| G3_null | mid | +0.007 | +0.040 |
| G3_null | steep | +0.001 | +0.045 |
| G4_flow_routed | flat | +0.017 | +0.008 |
| G4_flow_routed | mid | -0.022 | +0.010 |
| G4_flow_routed | steep | +0.007 | +0.024 |
| G5_directional_long | flat | +0.026 | +0.034 |
| G5_directional_long | mid | +0.020 | +0.015 |
| G5_directional_long | steep | +0.022 | +0.040 |
