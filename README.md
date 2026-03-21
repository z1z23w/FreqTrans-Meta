## Datasets

This repository uses two public SSVEP datasets released by the Tsinghua University BCI Lab:

1. **Benchmark Dataset for SSVEP-Based BCIs**
   - Paper: Wang, Y., Chen, X., Gao, X., & Gao, S. *A Benchmark Dataset for SSVEP-Based Brain-Computer Interfaces*. IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2017.
   - Official download: [Tsinghua BCI Lab Download Page](https://bci.med.tsinghua.edu.cn/download.html)

2. **BETA Database**
   - Paper: Liu, B., Huang, X., Wang, Y., Chen, X., & Gao, X. *BETA: A Large Benchmark Database Toward SSVEP-BCI Application*. Frontiers in Neuroscience, 2020.
   - Official download: [Tsinghua BCI Lab Download Page](https://bci.med.tsinghua.edu.cn/download.html)
   - Alternative download: [Figshare - The BETA database](https://figshare.com/articles/dataset/The_BETA_database/12264401)

### Notes
- This repository **does not redistribute the raw dataset files**.
- Please download the datasets from the official sources above and place them in your local data directory before running the code.
- Please cite the original dataset papers if you use this repository or the datasets in your research.
- If you have any questions about accessing the public datasets, you may also contact **3315127040@qq.com**.

### Expected data structure

```text
data/
├── Benchmark/
│   ├── S1.mat
│   ├── S2.mat
│   └── ...
└── BETA/
    ├── S1.mat
    ├── S2.mat
    └── ...
