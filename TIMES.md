# Times

GPU memory is the highest total of the whole laptop GPU, sampled every 2 s. Desktop and browser alone use about 500 to 850 MiB.

| step | start | end | minutes | highest GPU memory | note |
|---|---|---|---|---|---|
| 0 | 2026-12-30 06:32 | 2026-12-30 06:35 | 3 | 830 MiB | prior work, repo |
| 1 | 2026-12-30 06:35 | 2026-12-30 06:43 | 9 | 3856 MiB | GRU training, 5 seeds |
| 2 | 2026-12-30 06:43 | 2026-12-30 06:48 | 5 | 700 MiB | arm, control, cost of early starts |
| 3 | 2026-12-30 06:48 | 2026-12-30 06:54 | 6 | 677 MiB | comparison A, B, C; two bug fixes, step 2 repeated |
| 4 | 2026-12-30 06:54 | 2026-12-30 06:57 | 3 | 742 MiB | RGB-D tool detection |
| 5 | 2026-12-30 06:57 | 2026-12-30 07:03 | 6 | 516 MiB | ROS 2 nodes, bag, delay (no GPU use by this step) |
| 6 | 2026-12-30 07:03 | 2026-12-30 07:08 | 5 | 744 MiB | CAD holder, steps 2 to 4 repeated with it, first video |
| 8 | 2026-12-30 07:08 | 2026-12-30 07:09 | 1 | 516 MiB | README, LEARN.md, video |
| 9 | 2026-12-30 07:09 | 2026-12-30 07:14 | 4 | 744 MiB | search, two experiments (no GPU training) |
| 7 | 2026-12-31 09:28 | 2026-12-31 10:01 | 34 | 6853 MiB | public data set, GRU training (50 models, about 12 min on the GPU), replay, video |
