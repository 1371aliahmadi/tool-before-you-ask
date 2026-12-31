Test: 15 people, 575 real movements. Means over people, 95% intervals over people. GRU trained on simulated reaches only.

| model | 25% | 50% | 75% | calibration error |
|---|---|---|---|---|
| straight line | 63.0% [56.2%, 69.6%] | 99.1% [98.4%, 99.7%] | 100.0% [100.0%, 100.0%] | 0.017 [0.012, 0.036] |
| GRU | 72.2% [65.0%, 78.7%] | 98.6% [97.5%, 99.5%] | 99.6% [98.8%, 100.0%] | 0.179 [0.159, 0.197] |
| GRU minus line (paired, points) | +9.2 [+4.9, +13.7] | -0.6 [-1.7, +0.5] | -0.4 [-1.2, +0.0] | |
| worst person, straight line | 36.8% (person 22) | 97.1% (person 30) | 100% (everyone) | |
| worst person, GRU | 47.4% (person 22) | 94.1% (person 29) | 94.1% (person 29) | |
| straight line, with the movements on the authors' list | 63.1% [56.3%, 69.7%] | 99.2% [98.5%, 99.7%] | 99.8% [99.5%, 100.0%] | |
| GRU, with the movements on the authors' list | 71.9% [64.5%, 78.7%] | 98.5% [97.3%, 99.5%] | 99.7% [99.0%, 100.0%] | |

Mean of 5 training seeds. With real movements, they replace 50% of the 40000 simulated training tracks (each copy with fresh noise).

| people in training | 25% | 50% | 75% | calibration error | change at 50% against 0 people (paired, points) |
|---|---|---|---|---|---|
| 0 | 71.0% [64.1%, 76.9%] | 98.8% [97.9%, 99.6%] | 99.7% [99.2%, 100.0%] | 0.170 |  |
| 2 | 71.7% [65.5%, 77.1%] | 99.2% [98.5%, 99.7%] | 99.8% [99.4%, 100.0%] | 0.131 | +0.4 [-0.0, +0.8] |
| 5 | 71.8% [65.7%, 77.1%] | 99.2% [98.4%, 99.7%] | 99.8% [99.4%, 100.0%] | 0.129 | +0.4 [+0.1, +0.7] |
| 10 | 73.2% [67.0%, 78.6%] | 99.3% [98.6%, 99.8%] | 99.8% [99.4%, 100.0%] | 0.133 | +0.5 [+0.0, +1.0] |

| dropped, and why | test people | training people |
|---|---|---|
| movements to targets 4 to 7 | 600 | 640 |
| gap longer than 0.1 s | 0 | 0 |
| main movement does not begin at the start | 1 | 3 |
| on the authors' list | 24 | 17 |
| used | 575 | 620 |
| missing samples we had to fill | 0 | 0 |
| worst frame error after lining up [mm] | 7.8 | 5.3 |
