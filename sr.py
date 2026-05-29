import torch
import data as Data
import model as Model
import argparse
import logging
import core.logger as Logger
import core.metrics as Metrics
from core.wandb_logger import WandbLogger
from tensorboardX import SummaryWriter
import os
import numpy as np

if __name__ == "__main__":
    # 添加命令行参数解析
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='config/sr_sr3_16_128.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['train', 'val'],
                        help='Run either train(training) or val(generation)', default='train')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-enable_wandb', action='store_true')
    parser.add_argument('-log_wandb_ckpt', action='store_true')
    parser.add_argument('-log_eval', action='store_true')

    # parse configs
    args = parser.parse_args()
    # 读取 -c 指定的 JSON 配置文件
    opt = Logger.parse(args)
    # Convert to NoneDict, which return None for missing key.
    # 把普通 dict 递归转成 NoneDict
    opt = Logger.dict_to_nonedict(opt)

    # logging
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(None, opt['path']['log'],
                        'train', level=logging.INFO, screen=True)
    Logger.setup_logger('val', opt['path']['log'], 'val', level=logging.INFO)
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=opt['path']['tb_logger'])

    # -----------------------------
    # 1) 初始化 W&B 日志系统（可选）
    # -----------------------------
    # 如果命令行开启 -enable_wandb，则启用在线实验追踪
    if opt['enable_wandb']:
        # 延迟导入：只有真的启用时才 import，避免无依赖环境报错
        import wandb
        # 封装后的 W&B 日志器，内部处理 run 初始化、图像/指标上报等
        wandb_logger = WandbLogger(opt)
        # 声明一个用于验证曲线横轴的步数字段
        wandb.define_metric('validation/val_step')
        # 声明 epoch 指标（训练阶段每个 epoch 上报一次）
        wandb.define_metric('epoch')
        # 所有 validation/* 指标都以 val_step 作为 step 轴
        wandb.define_metric("validation/*", step_metric="val_step")
        # 本地维护验证步计数器（每次执行完整验证 +1）
        val_step = 0
    else:
        # 未启用时置空，后续统一用 if wandb_logger 判断
        wandb_logger = None

    # -----------------------------
    # 2) 构建数据集与 DataLoader
    # -----------------------------
    # 遍历配置中的 datasets（通常包含 train 和 val 两段）
    for phase, dataset_opt in opt['datasets'].items():
        # 当脚本是训练模式时，才创建 train_loader
        if phase == 'train' and args.phase != 'val':
            # 创建训练集对象（会进入 data/LRHR_dataset.py）
            train_set = Data.create_dataset(dataset_opt, phase)
            # 创建训练 DataLoader（batch、shuffle、num_workers 等在配置里）
            train_loader = Data.create_dataloader(
                train_set, dataset_opt, phase)
        # val_loader 在训练和验证模式下都要创建（训练中会周期性验证）
        elif phase == 'val':
            # 创建验证集对象
            val_set = Data.create_dataset(dataset_opt, phase)
            # 创建验证 DataLoader（通常 batch_size=1，顺序读取）
            val_loader = Data.create_dataloader(
                val_set, dataset_opt, phase)
    # 数据模块初始化结束日志
    logger.info('Initial Dataset Finished')

    # -----------------------------
    # 3) 构建模型（扩散模型封装）
    # -----------------------------
    # create_model -> model/model.py:DDPM，内部会构建 UNet + GaussianDiffusion
    diffusion = Model.create_model(opt)
    # 模型初始化结束日志
    logger.info('Initial Model Finished')

    # -----------------------------
    # 4) 训练状态初始化
    # -----------------------------
    # 当前全局迭代步（断点恢复时从 checkpoint 读取）
    current_step = diffusion.begin_step
    # 当前 epoch（断点恢复时从 checkpoint 读取）
    current_epoch = diffusion.begin_epoch
    # 训练总迭代上限
    n_iter = opt['train']['n_iter']

    # 如果配置了 resume_state，打印恢复信息
    if opt['path']['resume_state']:
        logger.info('Resuming training from epoch: {}, iter: {}.'.format(
            current_epoch, current_step))

    # 根据当前 phase（train/val）加载对应噪声日程（beta schedule）
    diffusion.set_new_noise_schedule(
        opt['model']['beta_schedule'][opt['phase']], schedule_phase=opt['phase'])
    # 分支 A: 训练流程
    if opt['phase'] == 'train':
        # 外层 while：控制全局训练步直到达到 n_iter
        while current_step < n_iter:
            # 每进入一轮 dataloader 视为新 epoch
            current_epoch += 1
            # 遍历当前 epoch 的训练 batch
            for _, train_data in enumerate(train_loader):
                # 每处理一个 batch，步数 +1
                current_step += 1
                # 防止超出目标步数（尤其最后一个 epoch）
                if current_step > n_iter:
                    break
                # 把 batch 放到模型设备（GPU/CPU）
                diffusion.feed_data(train_data)
                # 一次标准优化步骤：forward + backward + optimizer.step()
                diffusion.optimize_parameters()
                # -----------------------------
                # 4.1 训练日志（按 print_freq）
                # -----------------------------
                if current_step % opt['train']['print_freq'] == 0:
                    # 读取当前优化日志字典（如 l_pix）
                    logs = diffusion.get_current_log()
                    # 组装终端日志文本
                    message = '<epoch:{:3d}, iter:{:8,d}> '.format(
                        current_epoch, current_step)
                    # 遍历每个标量日志项
                    for k, v in logs.items():
                        # 追加到终端输出字符串
                        message += '{:s}: {:.4e} '.format(k, v)
                        # 同步写入 TensorBoard（横轴是 current_step）
                        tb_logger.add_scalar(k, v, current_step)
                    # 打印到控制台和 train.log
                    logger.info(message)

                    # 若启用 W&B，同步上报本次训练标量
                    if wandb_logger:
                        wandb_logger.log_metrics(logs)

                # -----------------------------
                # 4.2 周期性验证（按 val_freq）
                # -----------------------------
                if current_step % opt['train']['val_freq'] == 0:
                    # 累计 PSNR 的和，后续求平均
                    avg_psnr = 0.0
                    # 验证样本计数器
                    idx = 0
                    # 当前 epoch 的结果输出目录：results/<epoch>
                    result_path = '{}/{}'.format(opt['path']
                                                 ['results'], current_epoch)
                    # 确保目录存在
                    os.makedirs(result_path, exist_ok=True)

                    # 验证时切换到 val 噪声日程（可与 train 不同）
                    diffusion.set_new_noise_schedule(
                        opt['model']['beta_schedule']['val'], schedule_phase='val')
                    # 遍历验证集
                    for _,  val_data in enumerate(val_loader):
                        # 第几个验证样本
                        idx += 1
                        # 喂数据到模型
                        diffusion.feed_data(val_data)
                        # 执行推理（continous=False 返回最终 SR）
                        diffusion.test(continous=False)
                        # 取回可视化结果字典（SR/HR/LR/INF）
                        visuals = diffusion.get_current_visuals()
                        # 张量转 uint8 图像，便于保存与评估
                        sr_img = Metrics.tensor2img(visuals['SR'])  # uint8
                        hr_img = Metrics.tensor2img(visuals['HR'])  # uint8
                        lr_img = Metrics.tensor2img(visuals['LR'])  # uint8
                        fake_img = Metrics.tensor2img(visuals['INF'])  # uint8

                        # 保存可视化图片：HR 真值 / SR 结果 / LR 输入 / INF 条件图
                        Metrics.save_img(
                            hr_img, '{}/{}_{}_hr.png'.format(result_path, current_step, idx))
                        Metrics.save_img(
                            sr_img, '{}/{}_{}_sr.png'.format(result_path, current_step, idx))
                        Metrics.save_img(
                            lr_img, '{}/{}_{}_lr.png'.format(result_path, current_step, idx))
                        Metrics.save_img(
                            fake_img, '{}/{}_{}_inf.png'.format(result_path, current_step, idx))
                        # TensorBoard 图像面板：按宽度拼接 (INF | SR | HR)
                        tb_logger.add_image(
                            'Iter_{}'.format(current_step),
                            np.transpose(np.concatenate(
                                (fake_img, sr_img, hr_img), axis=1), [2, 0, 1]),
                            idx)
                        # 累计当前样本 PSNR
                        avg_psnr += Metrics.calculate_psnr(
                            sr_img, hr_img)

                        # 若启用 W&B，上传拼接图用于在线查看
                        if wandb_logger:
                            wandb_logger.log_image(
                                f'validation_{idx}', 
                                np.concatenate((fake_img, sr_img, hr_img), axis=1)
                            )

                    # 求整个验证集平均 PSNR
                    avg_psnr = avg_psnr / idx
                    # 验证完成后切回 train 噪声日程，继续训练
                    diffusion.set_new_noise_schedule(
                        opt['model']['beta_schedule']['train'], schedule_phase='train')
                    # 输出验证日志
                    logger.info('# Validation # PSNR: {:.4e}'.format(avg_psnr))
                    # 单独 val logger，会写入 val.log
                    logger_val = logging.getLogger('val')  # validation logger
                    logger_val.info('<epoch:{:3d}, iter:{:8,d}> psnr: {:.4e}'.format(
                        current_epoch, current_step, avg_psnr))
                    # TensorBoard 写入验证 PSNR 曲线
                    tb_logger.add_scalar('psnr', avg_psnr, current_step)

                    # 若启用 W&B，则以 validation/val_step 为横轴上报验证指标
                    if wandb_logger:
                        wandb_logger.log_metrics({
                            'validation/val_psnr': avg_psnr,
                            'validation/val_step': val_step
                        })
                        # 验证步计数 +1（下一次验证用新 step）
                        val_step += 1

                # -----------------------------
                # 4.3 周期性保存 checkpoint（按 save_checkpoint_freq）
                # -----------------------------
                if current_step % opt['train']['save_checkpoint_freq'] == 0:
                    # 终端提示保存中
                    logger.info('Saving models and training states.')
                    # 保存模型参数和优化器状态
                    diffusion.save_network(current_epoch, current_step)

                    # 若开启 wandb checkpoint 记录，也同步上传
                    if wandb_logger and opt['log_wandb_ckpt']:
                        wandb_logger.log_checkpoint(current_epoch, current_step)

            # 每个 epoch 结束上报 epoch 指标（当前代码记录 current_epoch-1）
            if wandb_logger:
                wandb_logger.log_metrics({'epoch': current_epoch-1})

        # 训练结束日志（注意：这里不额外执行最终保存）
        logger.info('End of training.')
    else:
        # -----------------------------
        # 分支 B: 仅验证/评估流程（phase=val）
        # -----------------------------
        logger.info('Begin Model Evaluation.')
        # 累计 PSNR/SSIM
        avg_psnr = 0.0
        avg_ssim = 0.0
        # 样本计数
        idx = 0
        # 结果输出目录（不按 epoch 分子目录）
        result_path = '{}'.format(opt['path']['results'])
        # 确保输出目录存在
        os.makedirs(result_path, exist_ok=True)
        # 遍历验证集
        for _,  val_data in enumerate(val_loader):
            # 当前第几个验证样本
            idx += 1
            # 喂数据
            diffusion.feed_data(val_data)
            # continous=True：返回完整反推过程序列（便于画过程图）
            diffusion.test(continous=True)
            # 取回模型输出字典
            visuals = diffusion.get_current_visuals()

            # 取 HR/LR/INF 图像用于保存或评估
            hr_img = Metrics.tensor2img(visuals['HR'])  # uint8
            lr_img = Metrics.tensor2img(visuals['LR'])  # uint8
            fake_img = Metrics.tensor2img(visuals['INF'])  # uint8

            # 结果保存模式：
            # - single: 保存每个扩散步的单图
            # - grid: 保存拼接过程图 + 最终 SR 图
            sr_img_mode = 'grid'
            if sr_img_mode == 'single':
                # single 模式：visuals['SR'] 是 [step, C, H, W]
                sr_img = visuals['SR']  # uint8
                # 反推序列长度
                sample_num = sr_img.shape[0]
                # 逐 step 保存
                for iter in range(0, sample_num):
                    Metrics.save_img(
                        Metrics.tensor2img(sr_img[iter]), '{}/{}_{}_sr_{}.png'.format(result_path, current_step, idx, iter))
            else:
                # grid 模式：先保存整条过程拼图
                sr_img = Metrics.tensor2img(visuals['SR'])  # uint8
                Metrics.save_img(
                    sr_img, '{}/{}_{}_sr_process.png'.format(result_path, current_step, idx))
                # 再单独保存最后一步 SR（最终结果）
                Metrics.save_img(
                    Metrics.tensor2img(visuals['SR'][-1]), '{}/{}_{}_sr.png'.format(result_path, current_step, idx))

            # 统一保存 HR/LR/INF，便于对照
            Metrics.save_img(
                hr_img, '{}/{}_{}_hr.png'.format(result_path, current_step, idx))
            Metrics.save_img(
                lr_img, '{}/{}_{}_lr.png'.format(result_path, current_step, idx))
            Metrics.save_img(
                fake_img, '{}/{}_{}_inf.png'.format(result_path, current_step, idx))

            # 以最终一步 SR 与 HR 计算评估指标
            eval_psnr = Metrics.calculate_psnr(Metrics.tensor2img(visuals['SR'][-1]), hr_img)
            eval_ssim = Metrics.calculate_ssim(Metrics.tensor2img(visuals['SR'][-1]), hr_img)

            # 累加到全量平均
            avg_psnr += eval_psnr
            avg_ssim += eval_ssim

            # 若启用 W&B 且打开 -log_eval，逐样本记录评估数据
            if wandb_logger and opt['log_eval']:
                wandb_logger.log_eval_data(fake_img, Metrics.tensor2img(visuals['SR'][-1]), hr_img, eval_psnr, eval_ssim)

        # 计算验证集平均 PSNR/SSIM
        avg_psnr = avg_psnr / idx
        avg_ssim = avg_ssim / idx

        # 输出最终验证日志
        logger.info('# Validation # PSNR: {:.4e}'.format(avg_psnr))
        logger.info('# Validation # SSIM: {:.4e}'.format(avg_ssim))
        # 同时写入 val.log
        logger_val = logging.getLogger('val')  # validation logger
        logger_val.info('<epoch:{:3d}, iter:{:8,d}> psnr: {:.4e}, ssim：{:.4e}'.format(
            current_epoch, current_step, avg_psnr, avg_ssim))

        # 若启用 W&B，上传汇总结果
        if wandb_logger:
            # log_eval 打开时，先把逐样本数据整理成表格上传
            if opt['log_eval']:
                wandb_logger.log_eval_table()
            # 上报最终平均指标
            wandb_logger.log_metrics({
                'PSNR': float(avg_psnr),
                'SSIM': float(avg_ssim)
            })
