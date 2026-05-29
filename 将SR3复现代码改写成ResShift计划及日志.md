### 分析两者差异
1. 前向过程及其终点   √
2. unet输出的预测   √
3. loss的形式 √
4. 反向过程（推理）的起点   √
5. 采样步数 √
6. 噪声调度的形式 √
7. 新增json/config √
8. network.py中增加resshift的选项 √

### 需要修改/新增的函数
1. set_new_noise_schedule(self, schedule_opt, device)
2. q_sample(self, x_start, y, t, noise=None)
3. q_posterior(self, x_start, x_t, y, t)
4. p_mean_variance(self, x_start, x_t, y, t)
5. p_sample(self, x, t, y=None)
6. p_sample_loop(self, x_in, continous=False)
7. p_losses(self, x_in, noise=None)
### 噪声调度

$$
\sqrt{\eta_t}
=
\sqrt{\eta_1}\ b_0^{\beta_t}
$$
$$
\beta_t
=
\left(\frac{t-1}{T-1}\right)^p(T-1)
$$
$$
b_0
=
\exp\left[
\frac{1}{2(T-1)}
\log\frac{\eta_T}{\eta_1}
\right]
$$

```python
def set_new_noise_schedule(self, schedule_opt, device):
        to_torch = partial(torch.tensor, dtype=torch.float32, device=device)
        n_timestep = schedule_opt['n_timestep']
        self.kappa = schedule_opt.get('kappa', 0.05)    
        p = schedule_opt.get('p', 0.5)
        eta_1 = schedule_opt.get('eta_1', 1e-5)
        eta_T = schedule_opt.get('eta_T', 1.0)

        assert n_timestep > 1
        assert eta_1 > 0 and eta_T > 0
        assert eta_T >= eta_1 # 我们希望噪声是从小到大递增的
        assert p > 0 
        
        b_0 = np.exp(1 / (2 * (n_timestep - 1)) * np.log(eta_T / eta_1))

        # 构造 /eta 序列
        self.num_timesteps = n_timestep
        eta = np.zeros(n_timestep + 1) # 初始化
        beta = np.zeros(n_timestep + 1)
        for t in range(1, n_timestep + 1):
            beta[t] = ((t - 1) / (n_timestep - 1)) ** p * (n_timestep - 1)
            eta[t] = eta_1 * (b_0 ** 2) ** beta[t]

        # \alpha_t
        alpha = np.zeros(n_timestep + 1)
        alpha[1:] = eta[1:] - eta[:-1]

        # 前向 buffer
        self.register_buffer('eta_t', to_torch(eta))
        self.register_buffer('alpha_t', to_torch(alpha))
        self.register_buffer('sigma_t', self.kappa * to_torch(np.sqrt(eta)))

        # 反向（后验）buffer
        posterior_var = np.zeros(n_timestep + 1)
        posterior_coef_x0 = np.zeros(n_timestep + 1)
        posterior_coef_xt = np.zeros(n_timestep + 1)

        for t in range(1, n_timestep + 1):
            posterior_coef_x0[t] = alpha[t] / eta[t]
            posterior_coef_xt[t] = eta[t-1] / eta[t]
            posterior_var[t] = (self.kappa**2) * eta[t-1] * alpha[t] / eta[t]

        self.register_buffer('posterior_var', to_torch(posterior_var))
        self.register_buffer('posterior_coef_x0', to_torch(posterior_coef_x0))
        self.register_buffer('posterior_coef_xt', to_torch(posterior_coef_xt))
```

### 前向过程

$$
x_t = x_0+\eta_t(y_0-x_0)+\kappa\sqrt{\eta_t}\epsilon
$$

```python
def q_sample(self, x_start, y, t, noise=None):
        e_0 = y - x_start
        noise = default(noise, lambda: torch.randn_like(x_start))

        curr_eta = extract(self.eta_t, t, x_start.shape)
        curr_sigma = extract(self.sigma_t, t, x_start.shape)

        return x_start + curr_eta * e_0 + curr_sigma * noise
```

### 真实后验计算

$$
q(x_{t-1}\mid x_t,x_0,y_0)
=
\mathcal{N}\left(
x_{t-1};\
\frac{\eta_{t-1}}{\eta_t}x_t+\frac{\alpha_t}{\eta_t}x_0,\
\kappa^2\frac{\eta_{t-1}}{\eta_t}\alpha_t\mathbf{I}
\right)
$$

```python
def q_posterior(self, x_start, x_t, y, t):
        posterior_mean = (
            extract(self.posterior_coef_xt, t, x_t.shape) * x_t +
            extract(self.posterior_coef_x0, t, x_t.shape) * x_start
        )
        posterior_var = extract(self.posterior_var, t, x_t.shape)

        return posterior_mean, posterior_var
```

### 反向过程均值方差计算

```python
def p_mean_variance(self, x, t, y=None):
        batch_size = x.shape[0]
        if not torch.is_tensor(t):
            t = torch.tensor([t], device=x.device, dtype=torch.long)
        # 将eta_t作为时间信息传给网络
        eta_t_val = extract(self.eta_t, t, (batch_size, 1))

        if y is not None:
            x_recon = self.denoise_fn(torch.cat([y, x], dim=1), eta_t_val)
        else:
            x_recon = self.denoise_fn(x, eta_t_val)
  
        model_mean, model_var = self.q_posterior(
            x_start=x_recon, x_t=x, y=y, t=t
        )

        return model_mean, model_var
```

### 反向过程

```python
    @torch.no_grad()
    def p_sample(self, x, t, y=None):
        model_mean, model_var = self.p_mean_variance(x=x, t=t, y=y)
        if t > 1:
            noise = torch.randn_like(x)
            return model_mean + noise * model_var.sqrt()
        else:
            return model_mean  # 最后一步不加噪声

    # 修改
    @torch.no_grad()
    def p_sample_loop(self, x_in, continous=False):
        device = self.eta_t.device
        sample_inter = max(1, self.num_timesteps // 10)
  
        if not self.conditional:
            shape = x_in
            img = torch.randn(shape, device=device)
            ret_img = img
            for i in tqdm(reversed(range(1, self.num_timesteps + 1)),
                          desc='sampling loop',total=self.num_timesteps
                          ):
              img = self.p_sample(img, i)
              if i % sample_inter == 0:
                  ret_img = torch.cat([ret_img, img], dim=0)
        else:
            y = x_in  # LR 条件图
            shape = y.shape
            # 修改采样起点
            img = y + self.kappa * torch.randn(shape, device=device)
            ret_img = y
            for i in tqdm(reversed(range(1, self.num_timesteps + 1)),
                          desc='sampling loop', total=self.num_timesteps):
                img = self.p_sample(img, i, y=y)
                if i % sample_inter == 0:
                    ret_img = torch.cat([ret_img, img], dim=0)

        if continous:
            return ret_img
        else:
            return ret_img[-1]
```


### Loss修改

```python
def p_losses(self, x_in, noise=None):

        x_start = x_in['HR']
        y = x_in['SR']
        b, c, h, w = x_start.shape
  
        # 均匀采样时间步
        t = torch.randint(1, self.num_timesteps + 1, (b,), device=x_start.device)
  
        # 前向
        x_noisy = self.q_sample(x_start=x_start, y=y, t=t, noise=noise)
  
        eta_t_cond = extract(self.eta_t, t, (b, 1))
  
        if not self.conditional:
            x_recon = self.denoise_fn(x_noisy, eta_t_cond)
        else:
            x_recon = self.denoise_fn(
                torch.cat([y, x_noisy], dim=1), eta_t_cond
            )
        
        loss = self.loss_func(x_recon, x_start)
        return loss
```

### 新增配置文件
修改model的部分即可

```json
    "model": {
        "which_model_G": "resshift",
        "finetune_norm": false,
        "unet": {
            "in_channel": 6,
            "out_channel": 3,
            "inner_channel": 64,
            "norm_groups": 16,
            "channel_multiplier": [
                1,
                2,
                4,
                8,
                16
            ],
            "attn_res": [],
            "res_blocks": 1,
            "dropout": 0
        },
        "beta_schedule": {
            "train": {
                "n_timestep": 15,
                "kappa": 0.05,
                "p": 0.8,
                "eta_1": 1e-5,
                "eta_T": 1.0
            },
            "val": {
                "n_timestep": 15,
                "kappa": 0.05,
                "p": 0.8,
                "eta_1": 1e-5,
                "eta_T": 1.0
            }
        },
        "diffusion": {
            "image_size": 512,
            "channels": 3,
            "conditional": true
        }
    },
```

但是为了跑通验证debug适配单gpu，我还做了以下修改，所以总的配置就是这样

```json
{
    "name": "sr_ffhq",
    "phase": "train", // train or val
    "gpu_ids": [
        0
    ],
    "path": { //set the path
        "log": "logs",
        "tb_logger": "tb_logger",
        "results": "results",
        "checkpoint": "checkpoint",
        "resume_state": null
        // "resume_state": "experiments/sr_ffhq_210806_204158/checkpoint/I640000_E37" //pretrain model or training state
    },
    "datasets": {
        "train": {
            "name": "FFHQ",
            "mode": "HR", // whether need LR img
            "dataroot": "dataset/ffhq_16_128",
            "datatype": "img", //lmdb or img, path of img files
            "l_resolution": 16, // low resolution need to super_resolution
            "r_resolution": 128, // high resolution
            "batch_size": 1,
            "num_workers": 1,
            "use_shuffle": true,
            "data_len": 40 // first 40 images for training
        },
        "val": {
            "name": "FFHQ_val",
            "mode": "LRHR",
            "dataroot": "dataset/ffhq_16_128_val",
            "datatype": "img",
            "l_resolution": 16,
            "r_resolution": 128,
            "data_len": 10 // data length in validation
        }
    },
    "model": {
        "which_model_G": "resshift", // use the ddpm, sr3 or resshift network structure
        "finetune_norm": false,
        "unet": {
            "in_channel": 6,
            "out_channel": 3,
            "inner_channel": 64,
            "channel_multiplier": [
                1,
                2,
                4,
                8,
                8
            ],
            "attn_res": [
                16
            ],
            "res_blocks": 2,
            "dropout": 0.2
        },
        "beta_schedule": { // ResShift shift schedule
            "train": {
                "n_timestep": 15,
                "kappa": 0.05,
                "p": 0.8,
                "eta_1": 1e-5,
                "eta_T": 1.0
            },
            "val": {
                "n_timestep": 15,
                "kappa": 0.05,
                "p": 0.8,
                "eta_1": 1e-5,
                "eta_T": 1.0
            }
        },
        "diffusion": {
            "image_size": 128,
            "channels": 3, //sample channel
            "conditional": true // unconditional generation or unconditional generation(super_resolution)
        }
    },
    "train": {
        "n_iter": 10000,
        "val_freq": 200,
        "save_checkpoint_freq": 1000,
        "print_freq": 10,
        "optimizer": {
            "type": "adam",
            "lr": 1e-4
        },
        "ema_scheduler": { // not used now
            "step_start_ema": 5000,
            "update_ema_every": 1,
            "ema_decay": 0.9999
        }
    },
    "wandb": {
        "project": "sr_ffhq"
    }
}
```

 
新增目录与文件
1. results_source/：从 results/ 中提取的 50 张 *_hr.png
2. val_source/：从上面分出最后 10 张作为验证集源图
3. dataset/ffhq_16_128/{hr_128,lr_16,sr_16_128} ：40 张训练数据，prepare_data.py 生成
4. dataset/ffhq_16_128_val_16_128/{hr_128,lr_16,sr_16_128}：10 张验证数据

跑debug
![[Pasted image 20260516202328.png]]
可以看到 PSNR 明显增加了 跑通
