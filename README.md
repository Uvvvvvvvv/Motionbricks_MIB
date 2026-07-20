# motionbricks-soma：在 BONES-SEED SOMA 数据上训练 NVIDIA MotionBricks

NVIDIA 的 [GR00T-WholeBodyControl / motionbricks](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/main/motionbricks)
模型是写死在 G1 机器人骨架上的。本仓库用**完全相同**的 VQVAE + pose + root 架构，
训练在 **77 关节的 SOMA Uniform 人体骨架**上，数据来自公开的 BONES-SEED及小批量业务数据。

**核心原则：模型 / 训练 / 推理代码全部是官方 MotionBricks 原版，未改动；唯一不同的是
数据（G1 → SOMA-77），以及 NVIDIA 没有开源、必须由我们补上的最小glue（真实数据
loader + 预处理）。** 官方公开版本的训练脚本只能跑合成随机数据。

---

## 一、组件、代码文件及位置

### 1.1 官方原版代码

| 组件 | 路径 | 说明 |
|------|------|------|
| 模型架构（VQVAE / 量化器） | `motionbricks/vqvae/neural_modules/vqvae.py`、`quantize_cnn_multihead.py`、`encdec*.py` | VQVAE 网络 + 多头 EMA 量化器 |
| 训练模型（Lightning） | `motionbricks/vqvae/models/motion_vqvae.py` | `MotionVQVAEModel`（loss、重建、脚滑、关节速度） |
| 运动表征 | `motionbricks/motionlib/core/motion_reps/dual_root_global_joints.py` | `GlobalRootGlobalJoints` 等 |
| 统计 / 调度器 / 工具 | `motionbricks/motionlib/core/utils/stats.py`、`motionlib/train/scheduler.py`、`motionbricks/helper/pl_util.py` | 归一化 stats、WarmupCosine、`load_motion_rep` |
| 推理 | `motionbricks/motion_backbone/inference/motion_inference.py`、`motionbricks/motion_backbone/demo/` | FullAgent 实时生成 |
| 合成数据集 | `motionbricks/data/synthetic_dataset.py` | 官方自检用随机数据 |
| 官方训练入口 | `scripts/train_vqvae.py`、`scripts/train_pose.py`、`scripts/train_root.py` | 合成数据，加载预训练 ckpt 的配置 |
| 官方推理入口 | `scripts/interactive_demo_g1.py` | G1 MuJoCo 实时 WASD demo |
| 安装 / 文档 | `setup.py`、`docs/motion_representation.md`、`docs/adding_your_own_dataset.md` | |

### 1.2 新增代码

| 组件 | 路径 | 说明 |
|------|------|------|
| **真实数据 loader** | `pipeline/data/motion_dataset.py` | 顶替 NVIDIA 未开源的 loader；返回与官方 `synthetic_dataset.collate_batch` **完全相同**的 dict 签名 |
| **统一 SOMA 训练入口** | `pipeline/train/train.py` | 读 SOMA 的 hparams + 真实 dataset，用 hydra `_target_` 实例化官方模型；支持 `--component vqvae/pose/root` |
| SOMA 骨架类 | `pipeline/skeletons/soma.py` | `SOMASkel77`（77 关节）+ `SOMABody25`（**去手指+面部，25 关节**，body-only，对齐官方无指骨架） |
| **Avatar08 骨架类** | `pipeline/skeletons/avatar08.py` | 业务通模 Biped 骨架：`Avatar08Full61`（61 关节）+ `Avatar08Body23`（**去手指，23 关节**，body-only） |
| 预处理：BVH→特征 | `pipeline/data/bvh_to_features.py` | BONES-SEED BVH → `GlobalRootGlobalJoints` 特征 `[T, feat_dim]`（SOMA 用） |
| **预处理：NPZ→特征** | `pipeline/data/npz_to_features.py` | Avatar08 npz → `GlobalRootGlobalJoints` 特征；可选 `--compare_mb930` 对拍校验 |
| 预处理：统计 | `pipeline/data/compute_stats.py` | 训练集逐维 mean/std |
| 预处理：特征扩增 / dual stats | `pipeline/data/inflate_features.py` | 由 global 子集特征补出 dual 维 stats（支持 soma / avatar08） |
| 工具：SOMA 骨架产物 | `pipeline/tools/build_skel_artifacts.py` | 由 kimodo 生成 SOMA `joints.p` / `parents.p` / `skeleton.yaml` |
| **工具：Avatar08 骨架产物** | `pipeline/tools/build_avatar08_skel_artifacts.py` | 由 npz `rest_world_positions` 直接生成 `joints.p`（根居中）/ `parents.p` / `skeleton.yaml` |
| 工具：配置生成 | `pipeline/tools/generate_soma_hparams.py` | 由 G1 hparams 派生 SOMA / Avatar08 版 `hparams.yaml` |
| 工具：manifest | `pipeline/tools/build_manifest.py` | 预扫描 clip 列表，避免 Ceph 上慢 stat |
| 工具：数据集划分 | `pipeline/tools/split_avatar08_dataset.py`、`build_split_manifests.py` | Avatar08 train/val/test manifest |
| **工具：VQVAE 评测** | `pipeline/tools/eval_vqvae.py`、`vqvae_recon_util.py` | test loss / perplexity；重建 body 特征 |
| **工具：VQVAE 重建导出** | `pipeline/tools/export_vqvae_recon_npz.py` | 将 VQVAE 重建合并回 61 关节 `.npz`（手指从源 clip 拷贝） |
| **工具：clip-to-clip MIB 推理** | `pipeline/tools/mib_clip_to_clip.py`、`mib_clip_to_clip_config.json` | Avatar08 离线关键帧插值（pose+root）；导出 bridge `.npz` |
| **工具：完整 clip 拼接** | `pipeline/tools/assemble_mib_full_npz.py` | GT 前缀 + MIB 插帧 + GT 后缀 → `{tag}_full.npz` |
| VQVAE val 模型 | `pipeline/train/vqvae_val_model.py` | Lightning val 阶段不更新 codebook EMA |

### 1.3 不在 git 的（配置 / 产物 / 数据 / 启动器，留在 Ceph）

| 项 | 路径 | 原因 |
|----|------|------|
| 上游原始克隆 | `GR00T-WholeBodyControl/` | 上游另一个 git 仓库；我们已把其中 `motionbricks/` 逐字节 vendored 进本仓库 |
| 配置 + 骨架 + stats | `out/motionbricks_<comp>_soma/version_1/{hparams.yaml,skeleton,stats}` | 属于 `out/` 产物（但生成它们的代码在 git，可复现） |
| 训练数据 | `datasets/motionbricks-soma/all/*.npy` | 预处理后的特征，数据不入库 |
| Taiji 启动器 | `taiji_upload_*/`、`taiji_submit_*` | 集群启动胶水，不属训练代码 |
| Docker 说明 | `docker/`（含镜像仓库密码） | 含凭据，不入库 |

---

## 二、"官方代码 + SOMA 数据"如何接线

SOMA 的配置 `out/motionbricks_<comp>_soma/version_1/hparams.yaml`（不在 git，但可由
`pipeline/tools/generate_soma_hparams.py` 生成）用 hydra `_target_` 直接实例化**官方类**，
仅把数据来源换成我们的 loader：

```yaml
model.pose_vqvae_network._target_: motionbricks.vqvae.neural_modules.vqvae.VQVAE
model._target_:                    motionbricks.vqvae.models.motion_vqvae.MotionVQVAEModel
motion_rep._target_:               motionbricks.motionlib.core.motion_reps.dual_root_global_joints.GlobalRootGlobalJoints
skeleton._target_:                 pipeline.skeletons.soma.SOMASkel77        # SOMA-77 骨架
data._target_:                     pipeline.data.motion_dataset.MotionDataset # ← 唯一替换
```

`pipeline/train/train.py` 只 import 三处：`motionbricks.helper.pl_util.load_motion_rep`、
`pipeline.data.motion_dataset.MotionDataset`、`motionbricks.data.synthetic_dataset.collate_batch`。
模型 / loss / 量化器 / 运动表征 100% 来自官方包。

---

## 三、数据准备（一次性）

官方模型吃的是**预处理后的 `GlobalRootGlobalJoints` 归一化特征**（`[T, feat_dim]` 的 `.npy`），
**不能直接喂原始 mocap**（`soma77_npz` 或 `soma_uniform/bvh`）。一次性流程：

```bash
# 0) 骨架产物（joints.p / parents.p / skeleton.yaml）
python -m pipeline.tools.build_skel_artifacts

# 1) BVH → 特征（全量 ~14 万 clip；输出 datasets/motionbricks-soma/all/<id>.npy + .json）
python -m pipeline.data.bvh_to_features \
    --bvh_root   <BONES-SEED>/soma_uniform/bvh \
    --output_dir datasets/motionbricks-soma/all \
    --skeleton_dir out/motionbricks_pose_soma/version_1/skeleton \
    --num_workers 11

# 2) 统计 mean/std（写到 out/motionbricks_<comp>_soma/version_1/stats/motion/）
python -m pipeline.data.compute_stats

# 3) 生成 SOMA 版 hparams.yaml
python -m pipeline.tools.generate_soma_hparams

# 4) 预扫描 manifest（强烈建议，避免 Ceph 慢扫描）
python -m pipeline.tools.build_manifest
```

> 32 卡训练实际使用的就是 `datasets/motionbricks-soma/all/`（已预处理完，约数万 clip）。

---

## 四、训练步骤

三个组件，顺序：**VQVAE（独立）→ pose（依赖 VQVAE ckpt）→ root（独立）**。

### 4.1 SOMA 真实数据路径（实际使用）

```bash
# (1) 训练 VQVAE 分词器
python -m pipeline.train.train --component vqvae --max_steps 2000001

# (2) 训练 pose 模型（自动从 hparams 里的 vqvae_model_ckpt_path 加载冻结的 VQVAE 权重）
python -m pipeline.train.train --component pose  --max_steps 2000001

# (3) 训练 root 模型（与 vqvae/pose 独立）
python -m pipeline.train.train --component root  --max_steps 2000001
```

多机多卡可加 `--devices <每节点GPU数> --num_nodes <节点数>`（32 卡 = 8×4）。
输出 ckpt 落在 `out/motionbricks_<comp>_soma/version_1/checkpoints/`。

**pose 依赖 VQVAE**：`MotionVQVAEModel` 把动作编码成离散 token 再喂给 pose backbone，
所以必须先有训练好的 VQVAE，且其 ckpt 路径写在 pose 的 `hparams.yaml` 里。

### 4.2 官方合成数据路径

```bash
python scripts/train_vqvae.py --max_steps 100
python scripts/train_pose.py  --max_steps 100   # 需要已有 VQVAE ckpt
python scripts/train_root.py  --max_steps 100
```

这三个是上游原版脚本，跑随机数据、从预训练 ckpt 目录读配置，用来验证管线能端到端跑通。

### 4.3 Body-only（去手指+面部）路径 —— 对齐官方无指骨架

**动机**：官方 MotionBricks 训练用的 **G1Skeleton34 本身没有手指关节**；
MotionBricks 论文（Table 2）与同源的 Kimodo 论文（§3）都写明 BONES 语料是
**body-only（无手指动作）、retarget 到约 27 关节的统一骨架**。BONES-SEED 的 SOMA
Uniform BVH 虽然有 77 关节，但 48 个手指关节几乎没有动画，面部 4 关节
（`HeadEnd`/`Jaw`/`LeftEye`/`RightEye`）对运动也无意义，喂给 tokenizer 是浪费容量。
因此**忠实的 SOMA 移植应当去掉手指与面部**。

实现方式：新增 `SOMABody25` 骨架（= `SOMASkel77` 去掉 48 手指 + 4 面部 → **25 关节**）。
**除骨架关节数外，运动表征 / VQVAE / 损失 / 训练循环全部是官方 skeleton-agnostic 代码，
未改动**（特征维度由 `skeleton.nbjoints` 自动推导）。整条 body-only 流水线写到独立的
`out/motionbricks_<comp>_soma_body/` 与 `datasets/motionbricks-soma-body/`，
**不覆盖**已有的 77 关节产物。

> 关节集合可调：丢弃规则集中在 `pipeline/skeletons/soma.py` 的
> `_BODY_DROP_NAME_SUBSTRINGS`（手指）与 `_BODY_DROP_EXACT_NAMES`（面部）。
> 若只想去手指、保留面部（29 关节），把 `_BODY_DROP_EXACT_NAMES` 置空即可
> （`build_skel_artifacts.py` 内有同名常量需同步）。

每帧特征维度：on-disk 全局子集 **306**（vs 77 关节的 930），dual stats **310**（vs 934）。

```bash
# 0) 骨架产物（25 关节；写到 out/motionbricks_<comp>_soma_body/version_1/skeleton）
python -m pipeline.tools.build_skel_artifacts --skeleton somabody25

# 1) BVH → 25 关节特征（输出 datasets/motionbricks-soma-body/all/<id>.npy）
python -m pipeline.data.bvh_to_features --skeleton somabody25 \
    --bvh_root   <BONES-SEED>/soma_uniform/bvh \
    --output_dir datasets/motionbricks-soma-body/all \
    --skeleton_dir out/motionbricks_pose_soma_body/version_1/skeleton \
    --num_workers 11

# 2) dual stats（310 维；写到 out/motionbricks_<comp>_soma_body/.../stats/motion）
python -m pipeline.data.inflate_features --skeleton somabody25 \
    --features_dir datasets/motionbricks-soma-body/all \
    --skeleton_dir out/motionbricks_pose_soma_body/version_1/skeleton \
    --output_dirs \
        out/motionbricks_vqvae_soma_body/version_1/stats/motion \
        out/motionbricks_pose_soma_body/version_1/stats/motion \
        out/motionbricks_root_soma_body/version_1/stats/motion

# 3) 生成 body-only hparams（_target_=SOMABody25，写到 *_soma_body 目录）
python -m pipeline.tools.generate_soma_hparams --skeleton somabody25

# 4) 训练（与 4.1 完全相同，仅多 --skeleton somabody25）
python -m pipeline.train.train --skeleton somabody25 --component vqvae --max_steps 2000001
python -m pipeline.train.train --skeleton somabody25 --component pose  --max_steps 2000001
python -m pipeline.train.train --skeleton somabody25 --component root  --max_steps 2000001
```

ckpt 落在 `out/motionbricks_<comp>_soma_body/version_1/checkpoints/`。
不带 `--skeleton somabody25` 时，所有命令仍走原 77 关节路径（行为不变）。

### 4.4 Avatar08 业务通模 body-only 路径 —— 用筛选数据训练

**动机**：不再用全量 SOMA 格式的 BONES-SEED，而是筛选出 **~9222 条 BONES-SEED + ~196 条业务**
clip，全部 **重定向到业务通模 Biped 骨架 `avatar08` 并导出为 `.npz`**（上游脚本
`avatar08_fbx_to_npz.py`）。训练思路与官方 MotionBricks **完全一致**，只是把骨架节点定义
从 SOMA 换成 Avatar08，且同样**只训 body-only（去手指）**。

**与 SOMA 路径的差异（仅数据侧）**：

| 维度 | SOMA body | Avatar08 body |
|------|-----------|---------------|
| 源数据 | `soma_uniform/bvh`（BVH, 120fps） | `filtered/**/*.npz`（npz, 30fps, 米） |
| 全骨架 | `SOMASkel77`（77 关节，根 `Hips`） | `Avatar08Full61`（61 关节，根 `Bip001`） |
| body 骨架 | `SOMABody25`（去 48 手指+4 面部） | `Avatar08Body23`（去 38 手指；`Bip001` 仍为根） |
| 预处理 | `bvh_to_features`（kimodo 解析 BVH） | `npz_to_features`（直接读 `local_rot_mats`+`root_pos_m`，**无需 kimodo**） |
| 骨架产物 | kimodo 的 `joints.p` | 由 npz `rest_world_positions` 根居中得到 `joints.p` |
| 每帧维度 | on-disk **306** / dual **310** | on-disk **282** / dual **286** |

`Bip001`（idx 0）是真正承载根平移的节点（`root_pos_m == world(Bip001)`，`Pelvis` 与其
重合），故保留为根，等价于 SOMA 的 `Hips`。运动表征 / VQVAE / 损失 / 训练循环全部是官方
skeleton-agnostic 代码，未改动；特征维度由 `skeleton.nbjoints` 自动推导。整条流水线写到独立的
`out/motionbricks_<comp>_avatar08_body/` 与 `datasets/motionbricks-avatar08-body/`。

> **所有需要 package 的步骤（0–4）都提交 Taiji 运行，不在本地容器跑**（参考 kimodo-flowmatching
> 的 Taiji 模板）。下面命令为容器内执行的逻辑，Taiji `start.sh` 里 `torchrun` / `python -m` 调用。

```bash
# 0) 骨架产物（23 关节；由一份 npz 的 rest pose 生成，根居中）
python -m pipeline.tools.build_avatar08_skel_artifacts \
    --example_npz <filtered>/business196/196/female__alert.npz

# 1) NPZ → 23 关节特征（先在 196 条上 smoke + 对拍校验 features_mb930）
python -m pipeline.data.npz_to_features \
    --npz_roots  <filtered>/business196/196 \
    --output_dir datasets/motionbricks-avatar08-body/all \
    --skeleton_dir out/motionbricks_vqvae_avatar08_body/version_1/skeleton \
    --max_clips 3 --compare_mb930          # 期望 max|Δ| 很小 => 约定正确

#    校验通过后跑全量（9222 解压好后把它的目录一起加进 --npz_roots；可 --num_shards 分片）
python -m pipeline.data.npz_to_features \
    --npz_roots  <filtered>/business196/196  <filtered>/Bonesseed9222 \
    --output_dir datasets/motionbricks-avatar08-body/all \
    --skeleton_dir out/motionbricks_vqvae_avatar08_body/version_1/skeleton \
    --num_shards 8 --shard 0

# 2) dual stats（286 维；写到 out/motionbricks_<comp>_avatar08_body/.../stats/motion）
python -m pipeline.data.inflate_features --skeleton avatar08body23 \
    --features_dir datasets/motionbricks-avatar08-body/all \
    --skeleton_dir out/motionbricks_vqvae_avatar08_body/version_1/skeleton \
    --output_dirs \
        out/motionbricks_vqvae_avatar08_body/version_1/stats/motion \
        out/motionbricks_pose_avatar08_body/version_1/stats/motion \
        out/motionbricks_root_avatar08_body/version_1/stats/motion

# 3) 生成 hparams（_target_=Avatar08Body23，写到 *_avatar08_body 目录）
#    只训 vqvae 可加 --components vqvae；训 pose 时需要 vqvae+pose
python -m pipeline.tools.generate_soma_hparams --skeleton avatar08body23

# 4) 训练（与 4.1 完全相同，仅 --skeleton avatar08body23）
python -m pipeline.train.train --skeleton avatar08body23 --component vqvae --max_steps 2000001
python -m pipeline.train.train --skeleton avatar08body23 --component pose  --max_steps 2000001
```

ckpt 落在 `out/motionbricks_<comp>_avatar08_body/version_1/checkpoints/`。
`pose` 仍依赖先训好的 `vqvae`（其 ckpt 路径已被 `generate_soma_hparams` 自动改写到
`*_avatar08_body`）。`build_avatar08_skel_artifacts` 会校验 npz 的 `joint_names` /
`parent_indices` 与 `Avatar08Full61` 完全一致，不一致会报错中止。

---

## 五、推理步骤

官方推理是 **MuJoCo 里的实时交互 demo**：由 `FullAgent` 组合 vqvae+pose+root 三个模型，
按 WASD 控制信号逐帧生成动作。

```bash
python scripts/interactive_demo_g1.py \
    --has_viewer        # 开 MuJoCo 可视化窗口（无显示器则去掉，纯跑帧）
    --max_steps 2000 \
    --num_runs 1
```

- 核心推理逻辑：`motionbricks/motion_backbone/inference/motion_inference.py` +
  `motionbricks/motion_backbone/demo/{full_agent,controllers,utils}.py`。
- 它会加载训练好的三个组件 ckpt，按 `controller` 给的控制信号实时 `generate_new_frames`。

> 说明：该 demo 是 **G1 专用**（依赖 G1 的 MuJoCo 场景与网格），且是**实时交互控制**，
> 不是离线关键帧插值。

### 5.1 Avatar08 离线 clip-to-clip MIB（motion in-betweening）

在 Avatar08 body23 上训好 **vqvae + pose + root** 后，可用官方
`motionbricks/motion_backbone/inference/motion_inference.py` 做**离线关键帧插值**：
给定 clip A 末尾 4 帧与 clip B 开头 4 帧约束，生成中间过渡动作，并导出与上游
`avatar08_fbx_to_npz.py` 兼容的 61 关节 `.npz`（body 来自模型，手指从 clip-A 源 npz 拷贝）。

**配置**：`pipeline/tools/mib_clip_to_clip_config.json`（clip id、keyframe、anchor、bridge 列表、insert 长度）。

```bash
# (1) clip-to-clip MIB 推理 → bridge-only .npz（仅过渡段，含首尾 4 帧边界 keyframe）
python -m pipeline.tools.mib_clip_to_clip \
    --config pipeline/tools/mib_clip_to_clip_config.json \
    --skeleton avatar08body23 \
    --pose_ckpt  out/motionbricks_pose_avatar08_body/version_1/checkpoints/model-step=0100000.ckpt \
    --root_ckpt  out/motionbricks_root_avatar08_body/version_1/checkpoints/model-step=0100000.ckpt \
    --out_dir    out/motionbricks_pose_avatar08_body/version_1/mib_clip_to_clip

# 可选：推理同时导出 full npz（见下一步拼接逻辑）
#   --assemble_full [--prefix_mode keyframe] [--suffix_mode keyframe]

# (2) 拼接完整 clip：GT 前缀 + MIB 纯插帧 + GT 后缀
python -m pipeline.tools.assemble_mib_full_npz \
    --config pipeline/tools/mib_clip_to_clip_config.json \
    --bridge_dir out/motionbricks_pose_avatar08_body/version_1/mib_clip_to_clip \
    --out_dir    out/motionbricks_pose_avatar08_body/version_1/mib_clip_to_clip/full
```

**拼接时间轴**（默认 `prefix_mode=suffix_mode=keyframe`）：

| 段 | 来源 | 帧范围 |
|----|------|--------|
| 前缀 | clip-A 原始 source npz | `[0 .. keyframe_A]`（含 keyframe） |
| 中间 | MIB bridge npz 去掉首尾各 4 帧 | 纯生成插帧 |
| 后缀 | clip-B 原始 source npz | `[keyframe_B .. end]` |

例：`neutral_5_to_surprised_ins30_full` = neutral_5 前 96 帧 + MIB 32 帧 + surprised 后 225 帧。

> MIB 约束锚点（`a_start` / `b_end`）与语义 keyframe 可能不同；若希望前缀一直播到
> `start_anchor` 再接入 MIB，拼接时加 `--prefix_mode start_anchor`。

**输出目录**（均在 `out/`，不入 git）：

- `mib_clip_to_clip/*.npz` — bridge-only（36 条 = 12 bridge × 3 insert）
- `mib_clip_to_clip/full/*_full.npz` — 完整拼接 clip
- `mib_clip_to_clip/summary.json`、`full/summary.json` — 帧数与路径汇总

Taiji 启动器在 Ceph 的 `taiji_upload_avatar08_mib_inference/`（按 `.gitignore` 不入库）。

### 5.2 VQVAE 测试集评测与重建导出

```bash
# test loss / perplexity
python -m pipeline.tools.eval_vqvae \
    --skeleton avatar08body23 \
    --ckpt out/motionbricks_vqvae_avatar08_body/version_1/checkpoints/model-step=0100000.ckpt \
    --manifest datasets/motionbricks-avatar08-body/test.manifest.json

# 导出 test 重建 .npz（body 来自 VQVAE，手指从源 npz 拷贝）
python -m pipeline.tools.export_vqvae_recon_npz \
    --skeleton avatar08body23 \
    --ckpt out/motionbricks_vqvae_avatar08_body/version_1/checkpoints/model-step=0100000.ckpt \
    --manifest datasets/motionbricks-avatar08-body/test.manifest.json \
    --out_dir out/motionbricks_vqvae_avatar08_body/version_1/recon_test_npz
```

---

## 六、依赖

容器内通过 `pip install -e .`（本仓库 `setup.py`）即可安装 `motionbricks`。其余第三方依赖：
`torch>=2.0`、`pytorch-lightning`、`hydra-core`、`omegaconf`、`vector-quantize-pytorch`、
`adam-atan2-pytorch`、`mujoco>=3.0`（仅推理 demo 用）、`kimodo`（仅 BVH 预处理用）。
