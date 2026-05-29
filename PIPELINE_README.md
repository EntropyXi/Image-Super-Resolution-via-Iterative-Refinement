# Image SR3 Pipeline Guide

本文档只讲一个主线：`数据集导入 -> 模型构建 -> 训练 -> 推理`。  
目标是让你读代码时先建立“流程脑图”，再进入每个函数细节。

## 1. 总览

这个仓库把流程分成 4 层：

1. 配置与脚本入口层（`sr.py` / `infer.py`）
2. 数据层（`data/__init__.py` + `data/LRHR_dataset.py`）
3. 模型封装层（`model/model.py`）
4. 网络与扩散核心层（`model/networks.py` + `model/sr3_modules/*`）

可以先记住一句话：

- `sr.py` 决定什么时候读数据、什么时候训练/验证、什么时候保存
- `DDPM` 类决定“如何调用网络做训练和推理”
- `GaussianDiffusion` 决定“训练损失怎么构造、反推采样怎么走”
- `UNet` 是每一步去噪预测噪声的主干网络

## 2. 配置是全局控制中枢

关键配置在 `config/sr_sr3_16_128.json`（或 `64_512` 版本）：

- `datasets`：数据路径、分辨率、数据格式（`img/lmdb`）
- `model.which_model_G`：选择 `sr3` 或 `ddpm`
- `model.beta_schedule`：训练/验证各自的噪声日程
- `train`：迭代数、验证频率、保存频率、学习率
- `path`：日志、结果、checkpoint 保存位置

`sr.py/infer.py` 启动后会执行：

1. `opt = Logger.parse(args)`：解析 JSON + 命令行参数
2. `opt = Logger.dict_to_nonedict(opt)`：把 dict 转成可容错访问的 `NoneDict`

所以后续代码里看到的 `opt[...]`，本质就是“当前运行配置对象”。

## 3. 数据集导入链条

### 3.1 入口：`sr.py` / `infer.py`

脚本中通过：

- `Data.create_dataset(dataset_opt, phase)`
- `Data.create_dataloader(dataset, dataset_opt, phase)`

创建 `train_loader` / `val_loader`。

### 3.2 工厂：`data/__init__.py`

`create_dataset()` 内部固定实例化 `LRHRDataset`，并传入：

- `dataroot`
- `datatype`（`img` 或 `lmdb`）
- `l_resolution` / `r_resolution`
- `split`（`train` 或 `val`）
- `need_LR=(mode == 'LRHR')`

### 3.3 实体：`data/LRHR_dataset.py`

`LRHRDataset` 做了两件事：

1. 在 `__init__` 中建立索引（LMDB 键或图片路径）
2. 在 `__getitem__` 中返回训练所需字典

返回字段含义：

- `SR`：双三次上采样后的条件输入图（不是模型输出）
- `HR`：高分辨率真值图
- `LR`：低分辨率图（按需返回）
- `Index`：样本索引

训练时常见 `mode: "HR"`，会返回 `SR + HR`；  
验证时常见 `mode: "LRHR"`，会返回 `LR + SR + HR`。

## 4. 模型构建链条

### 4.1 `Model.create_model(opt)` -> `DDPM`

`model/__init__.py` 调 `DDPM(opt)`，进入封装类 `model/model.py`。

### 4.2 `DDPM.__init__` 关键动作

1. `self.netG = networks.define_G(opt)` 构建真实网络
2. `self.set_loss()` 设置损失函数（L1/L2）
3. `self.set_new_noise_schedule(...)` 设置训练噪声日程
4. 若是训练阶段，创建优化器 `Adam`
5. `self.load_network()` 可选断点恢复

### 4.3 `networks.define_G(opt)` 真正拼装网络

按配置选择模块：

- `which_model_G == "sr3"` -> `model/sr3_modules/diffusion.py + unet.py`
- `which_model_G == "ddpm"` -> `model/ddpm_modules/*`

组装结果：

1. 先构建 `UNet`
2. 再用 `GaussianDiffusion(UNet, ...)` 包裹

也就是说，训练时 `self.netG(self.data)` 其实是进入 `GaussianDiffusion.forward()`。

## 5. 训练链条（`sr.py -p train`）

`sr.py` 中每个训练 step 的主干顺序：

1. `diffusion.feed_data(train_data)`：把 batch 放到设备
2. `diffusion.optimize_parameters()`：
   - `self.netG(self.data)` -> `GaussianDiffusion.p_losses(...)`
   - 计算噪声预测损失并反向传播
   - `optimizer.step()`
3. 按 `print_freq` 记录日志（TensorBoard/W&B）
4. 按 `val_freq` 进入验证
5. 按 `save_checkpoint_freq` 保存 `gen/opt` 两个文件

### 5.1 训练损失在扩散模块里如何算

`GaussianDiffusion.p_losses(x_in)` 大致过程：

1. 取真值 `x_start = x_in['HR']`
2. 随机采样时间步 `t` 和连续噪声强度
3. 对 `HR` 加噪得到 `x_noisy`
4. 条件模式下拼接输入：`cat([x_in['SR'], x_noisy], dim=1)`
5. `UNet` 预测噪声
6. 用 `L1/L2(noise, predicted_noise)` 得到损失

## 6. 推理链条（`infer.py` 或 `sr.py -p val`）

推理核心在：

1. `diffusion.feed_data(val_data)`
2. `diffusion.test(continous=...)`
3. `self.netG.super_resolution(self.data['SR'], continous)`
4. 进入 `GaussianDiffusion.p_sample_loop(...)` 逐步反推
5. 得到最终 `SR` 或整个反推序列

`continous` 语义：

- `False`：只返回最后一步最终 SR
- `True`：返回整个过程（可保存 `sr_process.png`）

## 7. 一次完整调用（从 batch 到结果）

以验证/推理为例：

1. DataLoader 返回 `{'SR','HR','LR',...}`
2. `feed_data` 放到 GPU
3. `test()` 调 `super_resolution()`
4. `p_sample_loop` 从随机噪声反推到清晰图（条件是 `SR`）
5. `get_current_visuals()` 取 `SR/INF/HR/LR`
6. `metrics.py` 里转图、保存图、算 PSNR/SSIM

## 8. 读代码建议（按你当前关注点）

建议顺序：

1. `config/sr_sr3_16_128.json`
2. `data/LRHR_dataset.py`
3. `sr.py`（训练主循环）
4. `model/model.py`（封装层）
5. `model/networks.py`（装配）
6. `model/sr3_modules/diffusion.py`（训练/采样核心）
7. `infer.py`（独立推理）

如果你已经看过注释版 `LRHR_dataset.py`、`sr.py`、`model.py`，下一步就集中啃 `diffusion.py` 即可。
