from io import BytesIO
import lmdb
from PIL import Image
from torch.utils.data import Dataset
import random
import data.util as Util


class LRHRDataset(Dataset):
    # dataroot: 数据根目录（lmdb 文件夹，或包含 hr/lr/sr 子目录的图片目录）
    # datatype: 数据类型，支持 'lmdb' 或 'img'
    # l_resolution / r_resolution: 低分辨率和高分辨率尺寸（例如 16 / 128）
    # split: 当前阶段，通常是 'train' 或 'val'，用于数据增强策略
    # data_len: 实际使用的数据条数，<=0 表示使用全量
    # need_LR: 是否需要返回 LR（有些配置只用 SR 作为条件，不显式用 LR）
    def __init__(self, dataroot, datatype, l_resolution=16, r_resolution=128, split='train', data_len=-1, need_LR=False):
        # 记录数据来源类型（'lmdb' 或 'img'）
        self.datatype = datatype
        # 保存低分辨率尺寸
        self.l_res = l_resolution
        # 保存高分辨率尺寸
        self.r_res = r_resolution
        # 保存用户希望使用的数据长度上限
        self.data_len = data_len
        # 保存是否需要 LR 图像
        self.need_LR = need_LR
        # 保存当前数据划分（train/val）
        self.split = split

        # 分支 1: 从 LMDB 读取（大规模训练常用，IO 更稳定）
        if datatype == 'lmdb':
            # 以只读方式打开 LMDB，关闭锁和预读，减少多进程读冲突
            self.env = lmdb.open(dataroot, readonly=True, lock=False,
                                 readahead=False, meminit=False)
            # 读取 LMDB 中记录的总样本数（键名为 "length"）
            with self.env.begin(write=False) as txn:
                self.dataset_len = int(txn.get("length".encode("utf-8")))
            # 若 data_len <= 0，则用全量数据
            if self.data_len <= 0:
                self.data_len = self.dataset_len
            else:
                # 若 data_len > 0，则限制为不超过真实数据量
                self.data_len = min(self.data_len, self.dataset_len)
        # 分支 2: 从图片目录读取（开发调试更直观）
        elif datatype == 'img':
            # 读取 SR 图（双三次上采样后的“退化高分辨率图”）路径列表
            self.sr_path = Util.get_paths_from_images(
                '{}/sr_{}_{}'.format(dataroot, l_resolution, r_resolution))
            # 读取 HR 真值图路径列表
            self.hr_path = Util.get_paths_from_images(
                '{}/hr_{}'.format(dataroot, r_resolution))
            # 按需读取 LR 原始低分辨率图路径列表
            if self.need_LR:
                self.lr_path = Util.get_paths_from_images(
                    '{}/lr_{}'.format(dataroot, l_resolution))
            # 以 HR 数量作为数据集长度基准
            self.dataset_len = len(self.hr_path)
            # 若 data_len <= 0，则使用全部样本
            if self.data_len <= 0:
                self.data_len = self.dataset_len
            else:
                # 否则截断到 data_len 与 dataset_len 的较小值
                self.data_len = min(self.data_len, self.dataset_len)
        else:
            # 非法类型直接报错，避免静默失败
            raise NotImplementedError(
                'data_type [{:s}] is not recognized.'.format(datatype))

    def __len__(self):
        # DataLoader 会调用该函数拿到样本总数
        return self.data_len

    def __getitem__(self, index):
        # 先占位，后面按不同数据源赋值
        img_HR = None
        img_LR = None

        # 路径 A: 从 LMDB 读取二进制图像数据
        if self.datatype == 'lmdb':
            # 开启只读事务（每次取样都在事务里读键值）
            with self.env.begin(write=False) as txn:
                # 按约定键名读取 HR 图像字节
                hr_img_bytes = txn.get(
                    'hr_{}_{}'.format(
                        self.r_res, str(index).zfill(5)).encode('utf-8')
                )
                # 按约定键名读取 SR 图像字节
                sr_img_bytes = txn.get(
                    'sr_{}_{}_{}'.format(
                        self.l_res, self.r_res, str(index).zfill(5)).encode('utf-8')
                )
                # 按需读取 LR 图像字节
                if self.need_LR:
                    lr_img_bytes = txn.get(
                        'lr_{}_{}'.format(
                            self.l_res, str(index).zfill(5)).encode('utf-8')
                    )
                # 若当前索引缺失（坏样本或键不存在），随机重采样直到拿到有效 HR/SR
                while (hr_img_bytes is None) or (sr_img_bytes is None):
                    # 在 [0, data_len-1] 内随机选一个替代索引
                    new_index = random.randint(0, self.data_len-1)
                    # 重新读取 HR
                    hr_img_bytes = txn.get(
                        'hr_{}_{}'.format(
                            self.r_res, str(new_index).zfill(5)).encode('utf-8')
                    )
                    # 重新读取 SR
                    sr_img_bytes = txn.get(
                        'sr_{}_{}_{}'.format(
                            self.l_res, self.r_res, str(new_index).zfill(5)).encode('utf-8')
                    )
                    # 若需要 LR，也同步重读 LR
                    if self.need_LR:
                        lr_img_bytes = txn.get(
                            'lr_{}_{}'.format(
                                self.l_res, str(new_index).zfill(5)).encode('utf-8')
                        )
                # 将字节流解码成 PIL 图像，并统一转成 RGB 三通道
                img_HR = Image.open(BytesIO(hr_img_bytes)).convert("RGB")
                img_SR = Image.open(BytesIO(sr_img_bytes)).convert("RGB")
                if self.need_LR:
                    img_LR = Image.open(BytesIO(lr_img_bytes)).convert("RGB")
        else:
            # 路径 B: 直接从文件路径读取图片并转 RGB
            img_HR = Image.open(self.hr_path[index]).convert("RGB")
            img_SR = Image.open(self.sr_path[index]).convert("RGB")
            if self.need_LR:
                img_LR = Image.open(self.lr_path[index]).convert("RGB")
        # need_LR=True: 返回 LR/SR/HR 三元组（常用于验证和可视化）
        if self.need_LR:
            # 统一做 transform + augment，并把像素缩放到 [-1, 1]
            [img_LR, img_SR, img_HR] = Util.transform_augment(
                [img_LR, img_SR, img_HR], split=self.split, min_max=(-1, 1))
            # 返回字典，训练/验证脚本按键取数据
            return {'LR': img_LR, 'HR': img_HR, 'SR': img_SR, 'Index': index}
        else:
            # need_LR=False: 仅返回 SR/HR（训练 SR3 条件扩散时常见）
            [img_SR, img_HR] = Util.transform_augment(
                [img_SR, img_HR], split=self.split, min_max=(-1, 1))
            # 不返回 LR，减少不必要内存和 IO
            return {'HR': img_HR, 'SR': img_SR, 'Index': index}
