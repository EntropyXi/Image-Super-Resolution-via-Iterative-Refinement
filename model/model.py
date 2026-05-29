import logging
from collections import OrderedDict

import torch
import torch.nn as nn
import os
import model.networks as networks
from .base_model import BaseModel
logger = logging.getLogger('base')


class DDPM(BaseModel):
    # DDPM 是该项目的“训练/推理包装器”：
    # - 持有真正的生成网络 self.netG（UNet + GaussianDiffusion）
    # - 对上层脚本提供统一接口：feed_data / optimize_parameters / test / save / load
    def __init__(self, opt):
        # 调用父类构造：初始化设备、训练起始步、epoch 等通用状态
        super(DDPM, self).__init__(opt)
        # -----------------------------
        # 1) 定义主网络并放到目标设备
        # -----------------------------
        # networks.define_G(opt) 会根据配置构建 ddpm/sr3 网络
        # self.set_device(...) 会把网络迁移到 GPU/CPU，并处理 DataParallel 场景
        self.netG = self.set_device(networks.define_G(opt))
        # 记录当前噪声日程所属阶段（train/val），避免重复设置
        self.schedule_phase = None

        # -----------------------------
        # 2) 初始化损失函数 + 训练噪声日程
        # -----------------------------
        # 设置 loss（L1 或 L2，定义在 diffusion 模块）
        self.set_loss()
        # 默认先设置训练阶段 noise schedule
        self.set_new_noise_schedule(
            opt['model']['beta_schedule']['train'], schedule_phase='train')
        # 仅在训练阶段需要优化器与日志字典
        if self.opt['phase'] == 'train':
            # 显式切到 train 模式（启用 dropout/bn 的训练行为）
            self.netG.train()
            # -----------------------------
            # 3) 选择需要优化的参数
            # -----------------------------
            # finetune_norm=True 时做“部分微调”：
            # 先冻结全部参数，再只放开名字包含 'transformer' 的参数
            if opt['model']['finetune_norm']:
                # 收集真正要交给优化器的参数列表
                optim_params = []
                # 遍历所有参数（name, tensor）
                for k, v in self.netG.named_parameters():
                    # 默认先冻结
                    v.requires_grad = False
                    # 命中目标子模块后再解冻
                    if k.find('transformer') >= 0:
                        # 允许梯度
                        v.requires_grad = True
                        # 把该参数清零（该仓库原始策略）
                        v.data.zero_()
                        # 加入优化器参数组
                        optim_params.append(v)
                        # 记录被微调的参数名
                        logger.info(
                            'Params [{:s}] initialized to 0 and will optimize.'.format(k))
            else:
                # 默认全量参数训练
                optim_params = list(self.netG.parameters())

            # 使用 Adam 构建生成器优化器（学习率来自配置）
            self.optG = torch.optim.Adam(
                optim_params, lr=opt['train']["optimizer"]["lr"])
            # 训练日志缓存字典（例如 l_pix）
            self.log_dict = OrderedDict()
        # -----------------------------
        # 4) 如有断点则恢复权重/优化器状态
        # -----------------------------
        self.load_network()
        # 打印网络结构与参数量，便于确认配置
        self.print_network()

    def feed_data(self, data):
        # 接收一个 batch，并迁移到当前设备（GPU/CPU）
        self.data = self.set_device(data)

    def optimize_parameters(self):
        # 清空历史梯度
        self.optG.zero_grad()
        # 前向：调用 self.netG(self.data)，返回扩散损失（总和形式）
        l_pix = self.netG(self.data)
        # 多卡/多样本场景下，将总损失按像素数做平均，稳定训练尺度
        b, c, h, w = self.data['HR'].shape
        l_pix = l_pix.sum()/int(b*c*h*w)
        # 反向传播
        l_pix.backward()
        # 参数更新
        self.optG.step()

        # 记录当前 step 损失供外层日志系统读取
        self.log_dict['l_pix'] = l_pix.item()

    def test(self, continous=False):
        # 推理前切 eval，关闭 dropout 等训练行为
        self.netG.eval()
        # 推理阶段不计算梯度，减少显存与加速
        with torch.no_grad():
            # 若包了 DataParallel，需要通过 .module 访问真实模型方法
            if isinstance(self.netG, nn.DataParallel):
                # 条件超分：输入是 data['SR']（双三次上采样图），输出 SR
                self.SR = self.netG.module.super_resolution(
                    self.data['SR'], continous)
            else:
                self.SR = self.netG.super_resolution(
                    self.data['SR'], continous)
        # 推理结束后切回 train，便于后续继续训练流程
        self.netG.train()

    def sample(self, batch_size=1, continous=False):
        # 无条件采样接口（本项目 SR 主线较少用）
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                self.SR = self.netG.module.sample(batch_size, continous)
            else:
                self.SR = self.netG.sample(batch_size, continous)
        # 与 test 一样，结束后恢复 train 模式
        self.netG.train()

    def set_loss(self):
        # 将损失函数注册到真实网络对象里（兼容 DataParallel）
        if isinstance(self.netG, nn.DataParallel):
            self.netG.module.set_loss(self.device)
        else:
            self.netG.set_loss(self.device)

    def set_new_noise_schedule(self, schedule_opt, schedule_phase='train'):
        # 仅当 phase 变化时才重新设置，避免重复构建 buffer
        if self.schedule_phase is None or self.schedule_phase != schedule_phase:
            # 更新当前 phase 标记
            self.schedule_phase = schedule_phase
            # 把新的 beta schedule 下发给 diffusion 模块
            if isinstance(self.netG, nn.DataParallel):
                self.netG.module.set_new_noise_schedule(
                    schedule_opt, self.device)
            else:
                self.netG.set_new_noise_schedule(schedule_opt, self.device)

    def get_current_log(self):
        # 返回当前 step 的训练日志字典（如 l_pix）
        return self.log_dict

    def get_current_visuals(self, need_LR=True, sample=False):
        # 统一输出可视化数据，供 sr.py / infer.py 保存图片与评估指标
        out_dict = OrderedDict()
        # sample=True 分支：只返回采样结果
        if sample:
            out_dict['SAM'] = self.SR.detach().float().cpu()
        else:
            # SR: 当前模型输出
            out_dict['SR'] = self.SR.detach().float().cpu()
            # INF: 推理输入（这里用 data['SR']，即上采样后的条件图）
            out_dict['INF'] = self.data['SR'].detach().float().cpu()
            # HR: 真值高分辨率图
            out_dict['HR'] = self.data['HR'].detach().float().cpu()
            # 如果请求 LR 且 batch 里存在 LR，就返回真实 LR
            if need_LR and 'LR' in self.data:
                out_dict['LR'] = self.data['LR'].detach().float().cpu()
            else:
                # 否则用 INF 占位（保证上层代码总能取到 LR 键）
                out_dict['LR'] = out_dict['INF']
        return out_dict

    def print_network(self):
        # 获取网络结构字符串与参数总量
        s, n = self.get_network_description(self.netG)
        # 区分单卡与 DataParallel 打印格式
        if isinstance(self.netG, nn.DataParallel):
            net_struc_str = '{} - {}'.format(self.netG.__class__.__name__,
                                             self.netG.module.__class__.__name__)
        else:
            net_struc_str = '{}'.format(self.netG.__class__.__name__)

        # 打印模型结构摘要
        logger.info(
            'Network G structure: {}, with parameters: {:,d}'.format(net_struc_str, n))
        # 打印完整结构文本
        logger.info(s)

    def save_network(self, epoch, iter_step):
        # 生成器权重保存路径：I<iter>_E<epoch>_gen.pth
        gen_path = os.path.join(
            self.opt['path']['checkpoint'], 'I{}_E{}_gen.pth'.format(iter_step, epoch))
        # 优化器状态保存路径：I<iter>_E<epoch>_opt.pth
        opt_path = os.path.join(
            self.opt['path']['checkpoint'], 'I{}_E{}_opt.pth'.format(iter_step, epoch))
        # -----------------------------
        # 1) 保存生成器参数
        # -----------------------------
        network = self.netG
        # DataParallel 时需要取出真实模型
        if isinstance(self.netG, nn.DataParallel):
            network = network.module
        # 拿到 state_dict
        state_dict = network.state_dict()
        # 全部转到 CPU 再保存，提升跨设备加载兼容性
        for key, param in state_dict.items():
            state_dict[key] = param.cpu()
        # BytesIO 绕开 PyTorch zip 序列化在 Windows 中文路径下的 bug
        import io
        gen_buf = io.BytesIO()
        torch.save(state_dict, gen_buf)
        with open(gen_path, 'wb') as f:
            f.write(gen_buf.getvalue())
        # -----------------------------
        # 2) 保存优化器与训练状态
        # -----------------------------
        # scheduler 目前未使用，先占位为 None
        opt_state = {'epoch': epoch, 'iter': iter_step,
                     'scheduler': None, 'optimizer': None}
        # 记录 Adam 内部动量等状态
        opt_state['optimizer'] = self.optG.state_dict()
        opt_buf = io.BytesIO()
        torch.save(opt_state, opt_buf)
        with open(opt_path, 'wb') as f:
            f.write(opt_buf.getvalue())

        # 保存完成日志
        logger.info(
            'Saved model in [{:s}] ...'.format(gen_path))

    def load_network(self):
        # resume_state 形如 ".../checkpoint/I640000_E37"（不带 _gen/_opt 后缀）
        load_path = self.opt['path']['resume_state']
        # 仅当配置了恢复路径才执行加载
        if load_path is not None:
            # 打印恢复提示
            logger.info(
                'Loading pretrained model for G [{:s}] ...'.format(load_path))
            # 生成器权重路径
            gen_path = '{}_gen.pth'.format(load_path)
            # 优化器状态路径
            opt_path = '{}_opt.pth'.format(load_path)
            # -----------------------------
            # 1) 加载生成器参数
            # -----------------------------
            network = self.netG
            if isinstance(self.netG, nn.DataParallel):
                network = network.module
            # strict=True: 键必须完全匹配（默认）
            # finetune_norm=True 时改为 strict=False，允许部分不匹配
            network.load_state_dict(torch.load(
                gen_path), strict=(not self.opt['model']['finetune_norm']))
            # network.load_state_dict(torch.load(
            #     gen_path), strict=False)
            # -----------------------------
            # 2) 训练阶段额外恢复优化器与步数
            # -----------------------------
            if self.opt['phase'] == 'train':
                # 读取优化器状态文件
                opt = torch.load(opt_path)
                # 恢复 Adam 内部状态
                self.optG.load_state_dict(opt['optimizer'])
                # 恢复全局 step（用于继续训练）
                self.begin_step = opt['iter']
                # 恢复 epoch（用于日志与保存命名）
                self.begin_epoch = opt['epoch']
