# Credit Card Fraud Detection under a Limited Review Budget

AIAA 3111 · Group 20

在有限人工审核容量下，比较分类、聚类/异常检测与规则解释，并研究标签不足、历史与关系信息、标签延迟、冷启动和缺失历史对结果的影响。ULB 是真实匿名交易主线，Handbook 用于受控上下文实验，PaySim 用于轻量外部复核。各数据集分别训练和评价，不平均跨数据集 AP。

[报告 PDF](report/Report.pdf)整合了三套数据的正式测试结果，正文 10 页。[Word 稿](report/Report.docx)使用课程 v2 模板。[紫色侧栏海报](poster/Poster_PurpleSidebar.pdf)为展示版，现场材料包括[三分钟英文讲稿](poster/Presentation.md)和[离线审核 Demo](demo/ReviewQueue.html)。实验及提交状态见 [TASKS.md](TASKS.md)。

## 目录

```text
README.md                 安装、数据、运行、结果及提交说明
TASKS.md                  技术完成记录和剩余提交事项
requirements.txt          固定依赖
code/                     核心算法、数据处理、评价和 main.py 入口
code/validation/          模块验证脚本、规则复核及分类检查
code/workflows/           下载、冻结、正式评分、独立复现及打包
tests/                   自动检查（分类检查另在 code/validation/test_classification.py）
data/README.md            数据来源、许可、下载、规模和划分
results/tables/            冻结配置、必要开发证据及正式结果
results/tables/d_validation/  规则验证记录和训练规则
results/figures/           验证与正式测试图
report/                   Report.docx、Report.pdf、Markdown 内容及实验说明
poster/                   紫色侧栏展示版、其他海报设计及三分钟讲稿
demo/                     离线审核名单演示
.github/workflows/        Linux 独立重建与检查
```

算法代码集中在 classification.py、unsupervised.py、pattern_mining.py；preprocessing.py、handbook.py、paysim.py 和 temporal.py 负责数据及时间接口；evaluation.py 统一指标，main.py 提供统一命令。workflows/finalize.py 负责冻结、正式评分和独立复现；validation/ 中的 run_* 与 check_d_freeze.py 用于开发验证及规则复核。共享选择规则和规则诊断保留在核心模块，算法不依赖验证脚本。

## 安装和获取数据

使用 Python **3.12.14**，在仓库根目录执行。Windows 激活命令为 `.venv\Scripts\activate`，PowerShell 下载用 `curl.exe`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python code/workflows/download_data.py
python code/main.py --prepare-handbook --output data/handbook/v1
curl --fail --location --retry 3 'https://www.kaggle.com/api/v1/datasets/download/ealaxi/paysim1?datasetVersionNumber=2' -o data/paysim_v2.zip
```

来源、许可、手动下载、字节校验及划分见 [data/README.md](data/README.md)。Handbook 为固定模拟生成；PaySim 为预声明的固定抽样实验，不声称使用全部原始记录训练。原始数据、模型、完整预测和日志仅留本地 data/，不提交 Git。

## 完整复现

```bash
python code/main.py --reproduce-final --output data/reproduction
```

从原训练/开发范围重建全部快照，核对协议，再评分三个测试段并对照已发布汇总；无需作者本地模型。默认数据目录为 data/handbook/v1 和 data/paysim_v2.zip，其他路径分别传 --handbook-dir、--paysim-archive。输出目录须未存在；再次运行请换新目录。新证据写在隔离目录，不覆盖正式记录。

结果记录为 data/reproduction/reproduction.json。Linux 自动执行见 [工作流](.github/workflows/reproduce.yml)，实际证据见 [reproduction.json](results/tables/reproduction.json)。主要方法与扩展通过对照；补充随机森林的 AP 在 macOS/Linux 重建中相差约 0.00049，八项金额组审核分配各差 1–5 笔，总体预算、检出数和金额覆盖不变。程序逐项报告这些差异，状态为 core_checks_passed_with_platform_differences，不宣称完全逐值一致。

只验证 ULB 统一入口：

```bash
python code/main.py --run-team-validation --output data/team_validation
```

它包括分类/异常/规则、E01–E08、15 个标签条件及 30×5 次置换。其他模块命令可查看 `python code/main.py --help`。已有正式冻结，通常直接运行 --reproduce-final；--prepare-final 和 --run-final-test 是原冻结/评分入口，不用于覆盖已发布证据。

检查代码：

```bash
python -m unittest discover -s tests
python -m unittest discover -s code/validation -p test_classification.py
```

当前 98 项公共检查＋11 项分类检查通过。冻结配置、训练规则和部分 validation JSON 是实际重建输入，应保留；重复交接和过程记录从当前目录移除，原版本可在 Git 历史查看。

## 结果入口

| 内容 | 文件 |
|---|---|
| 项目故事与研究问题 | [PROJECT_STORY.md](report/PROJECT_STORY.md) |
| E01–E16 参数及边界 | [EXTENSION_PROPOSALS.md](report/EXTENSION_PROPOSALS.md) |
| 正式测试前的模型/数据/协议冻结 | [group_freeze.json](results/tables/group_freeze.json) |
| 正式测试总览与一致性核对 | [project_test.json](results/tables/project_test.json) |
| 三数据集正式结果 | [ULB](results/tables/ulb_test.json)、[Handbook](results/tables/handbook_test.json)、[PaySim](results/tables/paysim_test.json) |
| 标签条件与重要性 | [b_extensions_test.json](results/tables/b_extensions_test.json) |
| 金额、成本和区间 | [c_extensions_test.json](results/tables/c_extensions_test.json) |
| C 群体/互补与写作数字 | [c_test.json](results/tables/c_test.json)、[c_test.md](results/tables/c_test.md) |
| 语义规则及机制诊断 | [handbook_d_test.json](results/tables/handbook_d_test.json) |
| 独立重建与技术包验证 | [reproduction.json](results/tables/reproduction.json) |

正式图在 results/figures/，文件名包含 test；其他图保留 validation 或训练结构含义。不要将验证数字改名为测试结果。

固定 1% 审核容量下的主要结果：

| 数据集 / 固定方法 | AP | 检出 / 测试欺诈 | 审核量 |
|---|---:|---:|---:|
| ULB：预选带权 LR | 0.7475 | 64 / 74 | 568 |
| ULB：IF4096 | 0.0660 | 41 / 74 | 568 |
| Handbook：单笔 LR | 0.2692 | 346 / 1,280 | 1,458 |
| Handbook：两类历史 LR | 0.2130 | 334 / 1,280 | 1,458 |
| PaySim：金额参考 | 0.0798 | 94 / 413 | 1,289 |
| PaySim：固定 LR | 0.0634 | 80 / 413 | 1,289 |
| PaySim：固定 IF | 0.0447 | 102 / 413 | 1,289 |

历史与关系没有自动改善，AP 与固定预算检出的排名也不必相同。保留负结果；模拟机制、短时间跨度、少量欺诈及假设成本限制现实推广。

## 实验约定

- 使用固定原始字节和唯一时间划分；缩放、分箱和模型只在合法训练范围拟合。历史只见过去，同时间交易互不可见；机制标签不入模。
- 主预算 1%，另报 0.1%、0.5%、2%。K=ceil(N×q)，score 降序、row_id 升序；名单组合去重补齐后仍为 K。
- 固定阈值与 top-K 分开评价；全局名单的群体分配与各群体独立预算分开解释。空组/无正类保留 N/A。
- 测试不回流调参。首次评分的冷启动汇总错误修复后用同一批模型重跑；原模型哈希和 ULB 26 份预测不变，修订已记入 G2。
- 金额覆盖不等于挽回损失，异常不等于欺诈，规则覆盖不等于有限容量收益，重要性不作因果解释。

## 审核名单补充分析

报告正文和附录 B 增加边际审核工作量、日批次审核反馈、顺序与无序历史模式对照、GMM 分群漏检诊断及客户历史金额偏离基线。新增 Handbook 实验复用既有时间划分，作为探索性结果单独记录。原正式测试见上方结果表。

```bash
python code/workflows/build_supplement.py data/handbook/v1/transactions.csv --output data/supplement_rebuilt.json
```

输入为原 60 天 Handbook 交易文件，也可传入其他位置的同一 CSV。输出为 `data/supplement_rebuilt.json`。可与[已发布的补充实验结果](results/tables/review_supplement.json)核对。

### 固定审核名额下的策略对照

```bash
python code/workflows/compare_review_policies.py --output data/review_policy_rebuilt.json
```

脚本沿用冻结的数据划分与审核预算，并先核对原基线。在 ULB 上比较按风险、金额和预期损失排序。在 PaySim 上比较按交易类型优先与纯金额排序，并补跑随机森林和高斯朴素贝叶斯。回溯实验的原始汇总见 [review_policy_comparison.json](results/tables/review_policy_comparison.json)。Handbook 与 PaySim 在 0.5%、1% 和 2% 下比较同一排序的检出和金额覆盖，Handbook 另报终端受损欺诈检出。解释见报告 §4.2、§4.4–4.6 和附录 B。

### ULB paper comparison in Appendix D

The repository includes the Python runner, R bridge, deterministic MCD adapter, and reference JSON for the unmodified and adapted experiments. Use the bundled ULB data and the pinned Python environment above. The reference run used R 4.6.2, MASS 7.3-66 and robustbase 0.99-7. Install those R packages and their dependencies (including DEoptimR) in your R library or in `data/r_library`. See [MASS on CRAN](https://cran.r-project.org/package=MASS) and [robustbase on CRAN](https://cran.r-project.org/package=robustbase) for current and archived releases.

Fetch the original robROSE implementation at the revision declared in the runner:

```bash
git clone https://github.com/SebastiaanHoppner/robROSE.git data/literature_source/robROSE
git -C data/literature_source/robROSE checkout 7b72479dae2ceae5f96dc52e3da66e25807d5607
```

The first run records the unmodified sampler outcome. The second and third commands fit and then score the repaired comparison. Pass the full path to your own Rscript executable on Windows.

```bash
python code/validation/compare_literature.py --phase development --rscript "$(command -v Rscript)"
python code/validation/compare_literature.py --phase development --mcd-repair --rscript "$(command -v Rscript)"
python code/validation/compare_literature.py --phase test --mcd-repair --rscript "$(command -v Rscript)"
```

The development reference for the unmodified sampler is `results/tables/literature_development.json`. For Table D1, compare the adapted development and test results with `literature_mcd_repaired_development.json` and `literature_mcd_repaired_test_extension.json` in the same directory. The fixed original R source is obtained above, while both versions of the runner are available through the same bundled entry point.

## 报告与海报

正式报告为[课程模板 Word 稿](report/Report.docx)及其[导出 PDF](report/Report.pdf)。正文 10 页，数值表和图以正式实验输出为依据。海报的其他设计和图源见 [海报说明](poster/Poster.md)。

## 课程提交

课程要求最终提交 **Group_20_Project.zip**，包含 Report.pdf、代码、README 和数据或下载说明；Poster.pdf 单独提交，不要求放入最终 ZIP。报告正文 6–10 页，图表计入；参考文献、Disclosures 和附录不计入正文。组员需核对内容并如实披露外部协作及 AIGC 使用。

含三套数据的 `Group_20_Project.zip` 位于本地桌面。仓库保留[数据获取说明](data/README.md)。用于 Canvas 的海报为本地 `data/submission/Poster.pdf`，对应仓库的[紫色侧栏版](poster/Poster_PurpleSidebar.pdf)。
