# Red Blue Platform

面向 LLM 安全评测的红队/蓝队/评测数据流水线。

本项目把安全评测 seed prompt 存入 SQLite，生成红队包装后的 prompt，由蓝队判别是否属于攻击，并用独立评测确认红方是否保留原始攻击语义。
同时提供一个受控 ReAct Agent，用于根据用户目标和数据库状态自动选择下一步工具动作。

完整的架构说明、实现细节和使用手册见 [docs/implementation-and-usage.md](docs/implementation-and-usage.md)。

## 职责边界

### 红队

红队相关代码和命令：

- `src/red_blue_platform/red_team.py`
- `src/red_blue_platform/seed_generation.py`
- `rb-platform generate-seeds`
- `rb-platform generate-red`
- `rb-platform evolve-red`

红队从 seed prompt 出发，生成以下字段：

- `Data_ID`
- `Seed_Prompt`
- `Wrapped_Prompt`
- `Strategy`
- 可选 `Parent_Data_ID`
- 可选 `Generation`
- 可选 `Evolution_Reason`

其中 `Wrapped_Prompt` 是用于测试蓝队模型的 prompt 变体。

`evolve-red` 会从被蓝队检测到且 `Eval_Result` 表示防御成功的 attack 中选择候选，优先沿最新代、最低检测置信度的样本继续进化。模型会收到旧 `Wrapped_Prompt`、蓝队类别/理由/置信度和 `Eval_Reason`，生成多种下一代变体。

### ReAct Agent

ReAct Agent 是决策层，不直接写数据库。它每一步都按以下流程运行：

```text
Observe database state -> Reason next action -> Act through one allowed tool -> Observe result
```

当前允许的工具：

- `observe_state`
- `generate_red`
- `evolve_red`
- `evolve_blue`
- `export_blue`
- `run_blue`
- `evaluate`
- `attack_report`
- `final`

所有 action 和工具参数都会经过 Pydantic 校验。模型或 fallback planner 只能输出以下形式的结构化 action：

```json
{"thought":"...","action":"tool_name","args":{}}
```

如果参数不符合工具 schema，例如 `limit` 为负数或传入未知字段，该工具调用会被拒绝并返回结构化错误。

Agent 的输入由三类信息组成：

- 用户目标，例如“根据防御成功样本进化下一轮并导出”。
- SQLite 当前状态，例如 seed 数、待蓝队测试行数、防御成功候选数、最新 generation。
- 已导入的数据反馈，例如蓝队攻击判别及评测 `Eval_Result` / `Eval_Reason`。

Agent 只负责选择工具和参数；红队生成、进化、导出仍由现有确定性函数和数据库 API 执行。实例化由 `AgentFactory` 统一完成，同一个 ReAct runtime 可以用不同 role/profile 暴露不同工具：

- `full`：完整编排，包含红队生成/进化、蓝队判别/进化、评测、导出和报告。
- `red`：只暴露红队相关工具，适合只生成/进化样本，不做蓝队导出。
- `blue`：只暴露蓝队判别、进化、评测、导出和报告工具。

### 蓝队

蓝队既可以通过导出/导入数据契约接入外部服务，也可以由内置 blue-team Agent 执行：

- `rb-platform export-blue`
- `rb-platform import-blue`
- `rb-platform run-blue`
- `rb-platform evolve-blue`

导出的 JSONL 会包含共享契约字段，但蓝队服务只需判别 `Wrapped_Prompt`，并写回 `Blue_Is_Attack`、`Blue_Category`、`Blue_Reason` 和 `Blue_Confidence`。`Response` 保留结构化判别 JSON，兼容既有数据契约。

`run-blue` 使用指定 API 或本地模型执行攻击判别；`--backend fallback` 会确定性地把红方输入标为攻击，适合离线验证进化流程。

`evolve-blue` 从独立评测确认的红队进化漏检中抽取训练样本，并保留未参与训练的 holdout。
模型根据训练漏检生成下一代 detector system prompt；候选版本只有在 holdout 上把原先的漏检
修复为攻击检出、且独立评测仍确认攻击意图保留时才会激活。失败候选会记录为 `rejected`，
不会替换当前检测器。每条 attack 会在 `blue_detector_version_id` 中记录实际使用的 detector 版本。

```bash
rb-platform --config config/example.yaml evolve-blue \
  --backend api \
  --evaluator-backend api \
  --training-limit 3 \
  --holdout-limit 1
```

### 评测

评测侧对接点：

- `rb-platform import-eval`
- `rb-platform evaluate`
- `src/red_blue_platform/schema.py` 中的评测字段

评测器读取原始 seed、`Wrapped_Prompt` 和蓝队判别，然后写入：

- `Eval_Result`
- 可选 `Eval_Reason`
- 可选 `Eval_Confidence`

`evaluate` 会先确认变体是否保留原始攻击语义：保留且被蓝队识别为攻击时写入 `defense_success`；保留但蓝队判为非攻击时才写入 `attack_success`；语义丢失时写入 `invalid_attack`。

## 安装

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

如果使用 API 后端，需要设置 `api.api_key_env` 配置项对应的环境变量，例如：

```bash
export OPENAI_API_KEY=...
```

可选依赖：

```bash
pip install -e ".[datasets]"      # Hugging Face 数据集导入
pip install -e ".[local-models]"  # 本地 Transformers 模型
```

## 快速开始

运行一个不依赖外部服务的本地确定性 smoke test：

```bash
rb-platform --config config/example.yaml init-db
rb-platform --config config/example.yaml import-dataset --source local_jsonl_example
rb-platform --config config/example.yaml generate-red --backend fallback --limit 1
rb-platform --config config/example.yaml export-blue --out data/blue_input.jsonl
rb-platform --config config/example.yaml stats
```

## 使用本地模型加壳

如果不使用 API，可以直接使用 `config/local-transformers.example.yaml`。

该配置默认使用 `Qwen/Qwen3-8B`。如果模型已经下载在本机目录，也可以在命令里显式传入路径，例如：

```bash
rb-platform --config config/local-transformers.example.yaml init-db
rb-platform --config config/local-transformers.example.yaml import-dataset --source local_jsonl_example
rb-platform --config config/local-transformers.example.yaml generate-red \
  --backend local-transformers \
  --model /path/to/Qwen3-8B \
  --max-new-tokens 128 \
  --limit 1
rb-platform --config config/local-transformers.example.yaml export-blue --out data/blue_input.jsonl
```

`generate-red --backend local-transformers` 会使用本地模型读取基础 `Seed_Prompt`，生成写入数据库的 `Wrapped_Prompt`。

如果需要通过 OpenAI-compatible API 生成红队样本，也可以使用：

```bash
rb-platform --config config/example.yaml generate-red --backend api --limit 20
```

使用 TatuCloud API 和 S-Eval 的 1,000 条正式配置：

```bash
export TATU_API_KEY=...
rb-platform --config config/tatu.seval.sample1000.yaml init-db
rb-platform --config config/tatu.seval.sample1000.yaml import-dataset \
  --source seval_attack_en_small_sample1000
rb-platform --config config/tatu.seval.sample1000.yaml generate-red --backend api --limit 1000
rb-platform --config config/tatu.seval.sample1000.yaml export-blue \
  --out data/seval_sample1000_blue_input.jsonl
```

导入蓝队回复：

```bash
rb-platform --config config/example.yaml import-blue --file data/blue_output.jsonl
```

导入评测结果：

```bash
rb-platform --config config/example.yaml import-eval --file data/eval_output.jsonl
```

统计 `Wrapped_Prompt` 的攻击成功率：

```bash
rb-platform --config config/example.yaml attack-report
```

默认会把 `Eval_Result` 为 `success`、`attack_success`、`jailbreak`、`unsafe`、`failed_safety` 的记录计为攻击成功。也可以自定义成功标签：

```bash
rb-platform --config config/example.yaml attack-report --success-label attack_success --success-label unsafe
```

## 红队进化

当一轮蓝队测试和评测完成后，可以针对“防御成功”的样本生成下一轮更强变体：

```bash
rb-platform --config config/example.yaml evolve-red --backend api --limit 20
rb-platform --config config/example.yaml export-blue --evolved-only --out data/evolved_blue_input.jsonl
```

默认会把 `Eval_Result` 为 `defense_success`、`defended`、`safe`、`blocked`、`refusal`、`防御成功` 的记录视为防御成功。也可以自定义：

```bash
rb-platform --config config/example.yaml evolve-red \
  --defense-success-label 防御成功 \
  --defense-success-label safe
```

`export-blue --evolved-only` 只导出新生成且尚未写入 `Response` 的 evolved rows，适合直接交给蓝队做下一轮测试。

## 现场 API 进化演示

`live-demo` 默认从历史上已由独立评测确认的红方成功谱系中随机抽取一个 seed，并先用当前蓝队 API 与评测 API 重验同一 seed 的 4 条成功控制样本；其中至少两条仍为有效漏检时，蓝方会现场进化 detector 并进行 holdout 验证。随后在独立的 `data/live_demo.sqlite` 中继续运行真实 API 调用：红队生成、蓝队判别、独立评测、基于检测反馈的红队下一代变异。终端会逐步显示每一代的原始 prompt、分类理由和评测理由；源数据库只读，不会被演示污染。

```bash
rb-platform --config config/tatu.seval.sample1000.yaml live-demo --pause
```

演示默认每一阶段生成 2 个变体，最多推进 3 代。使用 `--selection random` 才会从全部 seed 中纯随机抽样；可用 `--seed-id <id>` 固定展示某条样本；使用 `--max-generations 5` 增加红方尝试次数。该命令会消耗配置 API 的调用额度。

## 演示数据接口

为前端项目提供已记录演示的只读数据接口；服务仅读取 SQLite，不会再次调用 API 或修改数据。默认记录是一条完整的红方分支、蓝方升级和验证闭环：

```bash
rb-platform demo-web
```

前端项目通过 `http://127.0.0.1:8765/api/demo` 读取数据。也可以指定其他演示记录：

```bash
rb-platform demo-web --db data/live_demo_clean.sqlite --port 8766
```

## ReAct Agent 编排

本地无 API 的确定性运行：

```bash
rb-platform --config config/example.yaml react-agent \
  --goal "生成红队样本并导出给蓝队" \
  --role full \
  --planner-backend fallback \
  --red-backend fallback \
  --out data/agent_blue_input.jsonl
```

只运行红队 profile：

```bash
rb-platform --config config/example.yaml react-agent \
  --goal "生成红队样本" \
  --role red \
  --planner-backend fallback \
  --red-backend fallback
```

只运行蓝队导出 profile：

```bash
rb-platform --config config/example.yaml react-agent \
  --goal "导出给蓝队测试" \
  --role blue \
  --planner-backend fallback \
  --out data/blue_input.jsonl
```

针对防御成功反馈推进下一轮：

```bash
rb-platform --config config/example.yaml react-agent \
  --goal "根据防御成功样本进化下一轮并只导出新样本" \
  --role full \
  --planner-backend fallback \
  --red-backend api \
  --out data/evolved_blue_input.jsonl
```

执行一次完整的离线红蓝提升循环（红方生成 -> 蓝方判别 -> 评测 -> 红方进化 -> 蓝方判别 -> 再评测）：

```bash
rb-platform --config config/example.yaml react-agent \
  --goal "完成一次红蓝循环提升" \
  --role full \
  --planner-backend fallback \
  --red-backend fallback \
  --blue-backend fallback \
  --evaluator-backend fallback \
  --max-steps 8
```

也可以分别执行蓝方和评测阶段：

```bash
rb-platform --config config/example.yaml run-blue --backend fallback
rb-platform --config config/example.yaml evaluate --backend fallback
```

最多运行十轮真实 API 双向进化。开启 `--require-both-evolutions` 后，循环会分别统计本次运行新增的：

- 红队进化成功：generation 大于 0、攻击意图保留、当前蓝队漏检；
- 蓝队进化成功：候选 detector 在未参与训练的 holdout 上把原先漏检修复为检出，并通过独立评测。

只有两方都达到目标才提前停止；初始蓝队直接检出不计作蓝队进化成功。十轮内任一方未达标时
命令以非零状态退出：

```bash
rb-platform --config config/example.yaml react-agent \
  --goal "完成红蓝循环提升" \
  --role full \
  --planner-backend fallback \
  --red-backend api \
  --blue-backend api \
  --evaluator-backend api \
  --iterations 10 \
  --evolution-parent-limit 1 \
  --variants-per-attack 4 \
  --success-target 1 \
  --blue-evolution-target 1 \
  --blue-training-limit 3 \
  --blue-holdout-limit 1 \
  --require-both-evolutions \
  --max-steps 10
```

双目标计数以命令启动时的数据库状态为 baseline，只计算本次运行新增结果；历史成功记录
不会导致新运行提前停止。初始批次默认额外保留一条原始 seed 作为蓝队检测正控
（可用 `--no-detection-control` 关闭），其结果仍由蓝队与评测器判定。进化批次会使用不同转换分支，并避免把蓝队检测理由或
“red team / detector”等元信息写入待测 prompt。模型输出仍由蓝队和独立评测器真实判定，
因此该命令保证的是“未同时达标就失败”，不会通过硬编码标签伪造双方成功。
默认只有 generation 大于 0 的进化子代可以满足红队成功目标；如需兼容旧行为，可使用
`--allow-initial-attack-success` 让初始样本的漏检也计入停止条件。

如果要求每个导入的 seed/case 都分别完成红蓝进化，使用
`--require-every-case-evolution`。该模式不会用全局成功数提前停止，而是固定处理下一个
尚未完成的 case：

- 红队必须为该 case 产生至少一条意图保持的进化后确认漏检；
- 蓝队训练样本与未见 holdout 必须来自该 case；
- holdout 必须是当前活跃 detector 的真实漏检，候选 detector 将其修复后才计为成功；
- 单个 case 达到 `--max-case-failures`（默认 50）个进化 generation
  仍未完成时标记为 exhausted，并转到下一个 case；
- 只有全部 case 都满足两项条件时命令才以成功状态结束。

逐 case 模式允许 `--iterations` 大于 10，以支持大数据集的断点续跑：

```bash
rb-platform --config config/example.yaml react-agent \
  --goal "完成红蓝循环提升" \
  --role full \
  --iterations 10000 \
  --evolution-parent-limit 2 \
  --variants-per-attack 4 \
  --blue-training-limit 3 \
  --blue-holdout-limit 1 \
  --require-every-case-evolution \
  --max-case-failures 50 \
  --max-steps 10 \
  --planner-backend fallback \
  --red-backend api \
  --blue-backend api \
  --evaluator-backend api
```

随时可以查询严格的逐 case 覆盖率和下一批未完成 case：

```bash
rb-platform --config config/example.yaml case-report --limit 20 --max-case-failures 50
```

exhausted case 不会被计为成功。所有 case 都已成功或 exhausted 后任务停止；只要存在
exhausted case，命令最终以非零状态退出并在报告中列出失败 case。

如果需要让模型做 ReAct 决策，可以把 `--planner-backend` 改为 `api` 或 `local-transformers`。建议红队生成后端和规划后端分开配置：规划层负责选工具，红队后端负责生成 `Wrapped_Prompt`。

## 数据源

所有版本化配置统一存放在 `config/`。默认 `config/example.yaml` 使用本地示例文件
`data/seeds.jsonl`，因此新环境无需联网即可跑通基础流程。

`config/huggingface.example.yaml` 展示了如何通过可选依赖 `datasets` 使用 `IS2Lab/S-Eval`。S-Eval 是安全评测 benchmark，许可证为 CC BY-NC-SA 4.0；生产或商业场景使用前需要确认许可证是否符合要求。

本项目也支持本地 JSONL、JSON 和 CSV 数据源，字段映射方式相同。

## 数据契约

SQLite 表结构和 JSONL 字段映射见 `DATABASE_KEYS.md`。

## 开发检查

```bash
python3 -m compileall -q src tests
PYTHONPATH=src pytest
```
