# 流水线调用图与对象分发

本文档聚焦“调用关系”与“对象如何接力”，并配图帮助你从工程角度理解：

- 哪个脚本先调用谁
- 哪个类持有哪个对象
- 每个阶段的数据对象长什么样

## 1. 入口到核心：总调用图

```mermaid
flowchart TD
    A[sr.py 与 infer.py 入口脚本] --> B[Logger.parse 与 dict_to_nonedict 解析配置]
    B --> C[Data.create_dataset 与 create_dataloader 构建数据]
    B --> D[Model.create_model 创建模型]
    D --> E[DDPM]
    E --> F[networks.define_G 组装网络]
    F --> G[UNet]
    F --> H[GaussianDiffusion]
    C --> I[批数据字典 SR HR LR]
    I --> E
```

解释：

- 脚本层 `sr.py/infer.py` 是调度器
- `DDPM` 是中间适配层
- `GaussianDiffusion` 才是训练损失和采样过程的直接执行者

## 2. 对象关系图（谁持有谁）

```mermaid
flowchart TD
    A[DDPM] -->|netG| B[GaussianDiffusion]
    B -->|denoise_fn| C[UNet]
```

关键点：

- `DDPM.netG` 指向 `GaussianDiffusion`
- `GaussianDiffusion.denoise_fn` 指向 `UNet`
- 所以调用 `DDPM.netG(...)`，实际会进入扩散模块，再调用 UNet

## 3. 数据对象流转图（训练）

```mermaid
flowchart TD
    A[DataLoader 训练批次] --> B[sr.py 调用 feed_data]
    B --> C[sr.py 调用 optimize_parameters]
    C --> D[DDPM 调用 netG forward]
    D --> E[GaussianDiffusion 执行 p_losses]
    E --> F[q_sample 将 HR 加噪为 x_noisy]
    F --> G[UNet denoise_fn 输入 SR 与 x_noisy]
    G --> H[得到预测噪声]
    H --> I[计算损失]
    I --> J[反向传播并优化器更新]
    J --> K[写入 log_dict l_pix]
```

训练阶段的函数接力：

1. `sr.py` 拿 batch
2. `DDPM.optimize_parameters()` 调 `self.netG(self.data)`
3. `GaussianDiffusion.forward()` 转到 `p_losses()`
4. `p_losses()` 调 `UNet` 预测噪声并计算损失

## 4. 数据对象流转图（推理）

```mermaid
flowchart TD
    A[val_loader 验证批次] --> B[infer.py 或 sr.py val 调用 feed_data]
    B --> C[DDPM 调用 test]
    C --> D[GaussianDiffusion 执行 super_resolution]
    D --> E[p_sample_loop 反向时间步采样]
    E --> F[每一步调用 UNet denoise_fn]
    F --> G[p_sample 更新到前一状态]
    G --> H[得到最终 SR 或完整轨迹]
    H --> I[get_current_visuals 取可视化结果]
    I --> J[保存图像并计算指标]
```

推理阶段关键差异：

- 不做反向传播（`torch.no_grad()`）
- 不是直接输出一张图，而是“从噪声逐步反推”得到最终图

## 5. 函数调用地图（按文件）

### 5.1 数据侧

- `data/__init__.py`
  - `create_dataset(...)` -> `LRHRDataset(...)`
  - `create_dataloader(...)` -> `torch.utils.data.DataLoader(...)`
- `data/LRHR_dataset.py`
  - `__getitem__` -> 返回 `dict(SR, HR, LR?, Index)`

### 5.2 模型封装侧

- `model/__init__.py`
  - `create_model(opt)` -> `DDPM(opt)`
- `model/model.py`
  - `feed_data`：缓存 batch 到 `self.data`
  - `optimize_parameters`：训练一步
  - `test`：调用 `super_resolution`
  - `get_current_visuals`：组装可视化输出字典

### 5.3 网络核心侧

- `model/networks.py`
  - `define_G(opt)`：创建 `UNet` + `GaussianDiffusion`
- `model/sr3_modules/diffusion.py`
  - `forward` -> `p_losses`（训练）
  - `super_resolution` -> `p_sample_loop`（推理）
- `model/sr3_modules/unet.py`
  - `UNet.forward`：噪声预测主干

## 6. 关键对象字典（防止看混）

- `opt`：全局配置对象（嵌套 `NoneDict`）
- `self.data`（`DDPM` 内）：
  - 训练常见：`{'SR','HR','Index'}`
  - 验证常见：`{'LR','SR','HR','Index'}`
- `visuals = get_current_visuals()`：
  - `SR`：模型当前输出
  - `INF`：推理条件输入（这里对应 `data['SR']`）
  - `HR`：高分辨率真值
  - `LR`：低分辨率图（没有时退化为 `INF`）

## 7. 读图到读码的建议

先对着本文件里的图，按下面顺序点开代码：

1. `sr.py` 的训练循环
2. `model/model.py` 的 `optimize_parameters/test`
3. `model/sr3_modules/diffusion.py` 的 `p_losses/p_sample_loop`
4. `model/sr3_modules/unet.py` 的 `forward`

这样你每次看到一个函数，都能立刻知道它在整条调用链上的位置。
