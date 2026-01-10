import os
import time
import json
import shutil
import logging
import argparse
import numpy as np

import torch
import torch.utils.data
import torch.optim
import torchvision.transforms as transforms
import torch.backends.cudnn as cudnn

cudnn.benchmark = True

import lib.core.utils as utils
from lib.core.config import config
from lib.core.config import update_config
from lib.core.functions import train
from lib.core.lfw_eval import eval as lfw_eval
from lib.datasets.dataset import WebFace_LMDB
from lib.datasets.dataset import LFW_Image
from lib.models.fpn import LResNet50E_IR_Occ_SA as LResNet50E_IR_FPN
from lib.models.fpn import LResNet50E_IR_Occ_2D_SA
from lib.models.fpn import LResNet50E_IR_Occ_FC_SA
from lib.models.metrics import ArcMarginProduct
from lib.models.metrics import CosMarginProduct
from lib.models.metrics import SphereMarginProduct

# setup random seed
torch.manual_seed(0)
np.random.seed(0)

def parse_args():
    parser = argparse.ArgumentParser(description='Pytorch OccFace')
    parser.add_argument('--cfg', help='experiment configure file name', required=True, type=str)
    args, rest = parser.parse_known_args()
    update_config(args.cfg)

    parser.add_argument('--frequent', help='frequency of logging', default=config.TRAIN.PRINT_FREQ, type=int)
    parser.add_argument('--gpus', help='gpus', type=str)
    parser.add_argument('--workers', help='num of dataloader workers', type=int)
    parser.add_argument('--binary_thres', help='thres for binary mask', type=float)
    parser.add_argument('--soft_binary', help='whether use soft binary mask', type=int)
    parser.add_argument('--batch_size', help='batch size', type=int)
    parser.add_argument('--weight_pred', help='wegiht for pred loss', type=float)
    parser.add_argument('--pattern', help='num of pattern', type=int)
    parser.add_argument('--lr', help='init learning rate', type=float)
    parser.add_argument('--optim', help='optimizer type', type=str)
    parser.add_argument('--pretrained', help='whether use pretrained model', type=str)
    parser.add_argument('--debug', help='whether debug', default=0, type=int)
    parser.add_argument('--model', help=' model name', type=str)
    parser.add_argument('--loss', help=' loss type', type=str)
    parser.add_argument('--factor', help='factor of mask',  type=float)
    parser.add_argument('--ratio', help='ratio of masked img for training', default=4, type=int)
    
    # 新增断点续训相关参数
    parser.add_argument('--resume', help='resume from checkpoint', action='store_true')
    parser.add_argument('--resume_path', help='path to checkpoint file', type=str, default='')
    parser.add_argument('--auto_resume', help='automatically resume from latest checkpoint', action='store_true')
    
    args = parser.parse_args()

    return args

def reset_config(config, args):
    if args.gpus:
        config.TRAIN.GPUS = args.gpus
    if args.workers:
        config.TRAIN.WORKERS = args.workers
    if args.model:
        print('update model type')
        config.TRAIN.MODEL = args.model
    if args.loss:
        print('update loss type')
        config.LOSS.TYPE = args.loss
    if args.pattern:
        print('update pattern and num_mask')
        config.TRAIN.PATTERN = args.pattern
        config.TRAIN.NUM_MASK = len(utils.get_grids(*config.NETWORK.IMAGE_SIZE, args.pattern))
    if args.batch_size:
        print('update batch_size')
        config.TRAIN.BATCH_SIZE = args.batch_size
        config.TEST.BATCH_SIZE = args.batch_size
    if args.lr:
        print('update learning rate')
        config.TRAIN.LR = args.lr
    if args.pretrained =='No':
        print('update pretrained')
        config.NETWORK.PRETRAINED = ''
    if args.factor: 
        print('update factor')
        config.NETWORK.FACTOR = args.factor
    if args.optim:
        print('update optimizer type')
        config.TRAIN.OPTIMIZER = args.optim
        if args.optim == 'adam':
            config.TRAIN.LR = 1e-4
    if args.binary_thres:
        print('update binary_thres')
        config.TRAIN.BINARY_THRES = args.binary_thres
    if args.soft_binary:
        print('update soft_binary')
        config.TRAIN.SOFT_BINARY = args.soft_binary
    if args.weight_pred is not None:
        print('update wegiht_pred')
        config.LOSS.WEIGHT_PRED = args.weight_pred
    
    # 处理断点续训参数
    if args.resume or args.auto_resume:
        config.TRAIN.RESUME = True

def find_latest_checkpoint(output_dir):
    """查找最新的checkpoint文件"""
    checkpoint_path = os.path.join(output_dir, 'checkpoint.pth.tar')
    if os.path.exists(checkpoint_path):
        return checkpoint_path
    
    # 如果没有找到默认checkpoint，尝试查找最新的
    checkpoints = []
    if os.path.exists(output_dir):
        for file in os.listdir(output_dir):
            if file.startswith('checkpoint_epoch_') and file.endswith('.pth.tar'):
                checkpoints.append(os.path.join(output_dir, file))
    
    if checkpoints:
        # 按修改时间排序，返回最新的
        latest = max(checkpoints, key=os.path.getmtime)
        return latest
    
    return None

def load_checkpoint_with_resume(model, optimizer, classifier, lr_scheduler, 
                                final_output_dir, resume_path='', auto_resume=False, logger=None):
    """
    改进的checkpoint加载函数，支持多种断点续训模式
    """
    checkpoint_path = None
    
    # 1. 如果指定了具体路径，优先使用
    if resume_path and os.path.exists(resume_path):
        checkpoint_path = resume_path
        if logger:
            logger.info(f'Resuming from specified checkpoint: {checkpoint_path}')
    
    # 2. 如果启用自动恢复，查找最新的checkpoint
    elif auto_resume:
        checkpoint_path = find_latest_checkpoint(final_output_dir)
        if checkpoint_path and logger:
            logger.info(f'Auto-resuming from latest checkpoint: {checkpoint_path}')
    
    # 3. 使用默认的checkpoint路径
    else:
        checkpoint_path = os.path.join(final_output_dir, 'checkpoint.pth.tar')
        if not os.path.exists(checkpoint_path):
            checkpoint_path = None
    
    # 加载checkpoint
    if checkpoint_path and os.path.exists(checkpoint_path):
        if logger:
            logger.info(f'Loading checkpoint from {checkpoint_path}')
        
        checkpoint = torch.load(checkpoint_path)
        
        start_epoch = checkpoint['epoch']
        best_acc = checkpoint.get('best_acc', 0.0)
        
        # 加载模型权重
        model.load_state_dict(checkpoint['state_dict'])
        
        # 加载分类器权重
        if 'classifier' in checkpoint:
            classifier.load_state_dict(checkpoint['classifier'])
        
        # 加载优化器状态
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
        
        # 加载学习率调度器状态
        if 'lr_scheduler' in checkpoint and lr_scheduler is not None:
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        
        if logger:
            logger.info(f'Successfully loaded checkpoint from epoch {start_epoch}')
            logger.info(f'Best accuracy so far: {best_acc:.5f}')
        
        return start_epoch, model, optimizer, classifier, lr_scheduler, best_acc
    else:
        if logger:
            logger.info('No checkpoint found, starting from scratch')
        return config.TRAIN.START_EPOCH, model, optimizer, classifier, lr_scheduler, 0.0

def save_checkpoint_enhanced(state, is_best, output_dir, filename='checkpoint.pth.tar', 
                            keep_checkpoint_num=5, logger=None):
    """
    增强的checkpoint保存函数
    - 保存最新的checkpoint
    - 保存最佳模型
    - 保存最近N个epoch的checkpoint（可选）
    """
    # 1. 保存当前checkpoint
    checkpoint_path = os.path.join(output_dir, filename)
    torch.save(state, checkpoint_path)
    if logger:
        logger.info(f'Saved checkpoint to {checkpoint_path}')
    
    # 2. 如果是最佳模型，额外保存
    if is_best:
        best_path = os.path.join(output_dir, 'model_best.pth.tar')
        shutil.copyfile(checkpoint_path, best_path)
        if logger:
            logger.info(f'Saved best model to {best_path}')
    
    # 3. 保存带epoch编号的checkpoint（用于保留历史）
    if keep_checkpoint_num > 0:
        epoch_checkpoint = os.path.join(output_dir, f'checkpoint_epoch_{state["epoch"]}.pth.tar')
        shutil.copyfile(checkpoint_path, epoch_checkpoint)
        
        # 清理旧的checkpoint，只保留最近N个
        cleanup_old_checkpoints(output_dir, keep_checkpoint_num, logger)

def cleanup_old_checkpoints(output_dir, keep_num, logger=None):
    """清理旧的checkpoint文件，只保留最近的N个"""
    checkpoints = []
    for file in os.listdir(output_dir):
        if file.startswith('checkpoint_epoch_') and file.endswith('.pth.tar'):
            file_path = os.path.join(output_dir, file)
            checkpoints.append((file_path, os.path.getmtime(file_path)))
    
    # 按时间排序
    checkpoints.sort(key=lambda x: x[1], reverse=True)
    
    # 删除旧的checkpoint
    for checkpoint_path, _ in checkpoints[keep_num:]:
        try:
            os.remove(checkpoint_path)
            if logger:
                logger.info(f'Removed old checkpoint: {checkpoint_path}')
        except Exception as e:
            if logger:
                logger.warning(f'Failed to remove {checkpoint_path}: {e}')

def main():
    # --------------------------------------model----------------------------------------
    args = parse_args()
    reset_config(config, args)
    os.environ['CUDA_VISIBLE_DEVICES'] = config.TRAIN.GPUS

    if args.debug:
        logger, final_output_dir, tb_log_dir = utils.create_temp_logger()
    else:
        logger, final_output_dir, tb_log_dir = utils.create_logger(
            config, args.cfg, 'train')

    model = {
        'LResNet50E_IR_FPN': LResNet50E_IR_FPN(num_mask=config.TRAIN.NUM_MASK),
        'LResNet50E_IR_Occ_2D': LResNet50E_IR_Occ_2D_SA(num_mask=config.TRAIN.NUM_MASK),
        'LResNet50E_IR_Occ_FC': LResNet50E_IR_Occ_FC_SA(num_mask=config.TRAIN.NUM_MASK),
    }[config.TRAIN.MODEL]

    # choose the type of loss 512 is dimension of feature
    classifier = {
        'ArcMargin': ArcMarginProduct(512, config.DATASET.NUM_CLASS),
        'CosMargin': CosMarginProduct(512, config.DATASET.NUM_CLASS),
        'SphereMargin': SphereMarginProduct(512, config.DATASET.NUM_CLASS),
    }[config.LOSS.TYPE]

    # --------------------------------loss function and optimizer-----------------------------
    optimizer_sgd = torch.optim.SGD([{'params': model.parameters()}, {'params': classifier.parameters()}],
                                lr=config.TRAIN.LR,
                                momentum=config.TRAIN.MOMENTUM,
                                weight_decay=config.TRAIN.WD)
    optimizer_adam = torch.optim.Adam([{'params': model.parameters()}, {'params': classifier.parameters()}],
                                lr=config.TRAIN.LR)
    if config.TRAIN.OPTIMIZER == 'sgd':
        optimizer = optimizer_sgd
    elif config.TRAIN.OPTIMIZER == 'adam':
        optimizer = optimizer_adam
    else:
        raise ValueError('unknown optimizer type')

    criterion = torch.nn.CrossEntropyLoss().cuda()

    # 创建学习率调度器（在加载checkpoint之前）
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, config.TRAIN.LR_STEP, config.TRAIN.LR_FACTOR)

    # 初始化变量
    start_epoch = config.TRAIN.START_EPOCH
    best_acc = 0.0

    # -------------------- 改进的断点续训逻辑 --------------------
    # 1. 如果有预训练模型且不是断点续训，则加载预训练权重
    if config.NETWORK.PRETRAINED and not config.TRAIN.RESUME:
        logger.info('Loading pretrained model...')
        model, classifier = utils.load_pretrained(model, classifier, final_output_dir)

    # 2. 如果启用断点续训，加载checkpoint
    if config.TRAIN.RESUME:
        start_epoch, model, optimizer, classifier, lr_scheduler, best_acc = \
            load_checkpoint_with_resume(
                model, optimizer, classifier, lr_scheduler,
                final_output_dir, 
                resume_path=args.resume_path,
                auto_resume=args.auto_resume,
                logger=logger
            )
        logger.info(f'Resuming training from epoch {start_epoch}')
        logger.info(f'Current best accuracy: {best_acc:.5f}')

    gpus = [int(i) for i in config.TRAIN.GPUS.split(',')]
    gpus = range(len(gpus))
    model = torch.nn.DataParallel(model, device_ids=gpus).cuda()
    classifier = torch.nn.DataParallel(classifier, device_ids=gpus).cuda()

    logger.info('Configs: \n' + json.dumps(config, indent=4, sort_keys=True))
    logger.info('Args: \n' + json.dumps(vars(args), indent=4, sort_keys=True))

    # ------------------------------------load image---------------------------------------
    if config.TRAIN.MODE in ['Mask', 'Occ']:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ColorJitter(brightness=0.125, contrast=0.125, saturation=0.125),
            transforms.RandomCrop(config.NETWORK.IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])

    dataset = WebFace_LMDB(config.DATASET.LMDB_FILE, config.TRAIN.MODE, 
                           config.NETWORK.IMAGE_SIZE, config.TRAIN.PATTERN, 
                           ratio=args.ratio, transform=train_transform)
    
    logger.info(f"LMDB file: {config.DATASET.LMDB_FILE}")
    logger.info(f"Train mode: {config.TRAIN.MODE}")
    logger.info(f"Pattern: {config.TRAIN.PATTERN}")
    logger.info(f"Dataset length: {len(dataset)}")

    train_loader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=config.TRAIN.BATCH_SIZE*len(gpus), 
        shuffle=config.TRAIN.SHUFFLE,
        num_workers=4, 
        pin_memory=True)

    test_loader = torch.utils.data.DataLoader(
        LFW_Image(config, test_transform),
        batch_size=config.TEST.BATCH_SIZE*len(gpus), 
        shuffle=config.TEST.SHUFFLE,
        num_workers=4, 
        pin_memory=True)

    logger.info(f'Length of train Database: {len(train_loader.dataset)}  Batches: {len(train_loader)}')
    logger.info(f'Number of Identities: {config.DATASET.NUM_CLASS}')

    # ----------------------------------------train----------------------------------------
    start = time.time()
    best_model = False
    best_keep = [0.0, 0.0, 0.0]
    
    for epoch in range(start_epoch, config.TRAIN.END_EPOCH):
        logger.info(f'\n{"="*50}')
        logger.info(f'Epoch [{epoch}/{config.TRAIN.END_EPOCH}]')
        logger.info(f'{"="*50}')

        train(train_loader, model, classifier, criterion, optimizer, epoch, tb_log_dir, config)
        acc, acc_occ, tar_occ = lfw_eval(model, None, config, test_loader, tb_log_dir, epoch)

        perf_acc = acc if config.TRAIN.MODE == 'Clean' else acc_occ

        lr_scheduler.step()

        if perf_acc > best_acc:
            best_acc = perf_acc
            best_keep = [acc, acc_occ, tar_occ]
            best_model = True
        else:
            best_model = False

        logger.info(f'Current accuracy: {perf_acc:.5f}')
        logger.info(f'Best accuracy: {best_acc:.5f}')
        logger.info(f'Saving checkpoint to {final_output_dir}')
        
        # 使用增强的保存函数
        save_checkpoint_enhanced({
            'epoch': epoch + 1,
            'model': args.cfg,
            'state_dict': model.module.state_dict(),
            'perf': perf_acc,
            'best_acc': best_acc,  # 保存最佳准确率
            'optimizer': optimizer.state_dict(),
            'classifier': classifier.module.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),  # 保存学习率调度器状态
            'config': config,  # 保存配置
        }, best_model, final_output_dir, keep_checkpoint_num=3, logger=logger)

    # save best model with its acc
    time_str = time.strftime('%Y-%m-%d-%H-%M')
    best_model_path = os.path.join(final_output_dir, 'model_best.pth.tar')
    if os.path.exists(best_model_path):
        final_best_path = os.path.join(
            final_output_dir, 
            f'model_best_{time_str}_{best_keep[0]:.4f}_{best_keep[1]:.4f}_{best_keep[2]:.4f}.pth.tar'
        )
        shutil.move(best_model_path, final_best_path)
        logger.info(f'Saved final best model to {final_best_path}')

    end = time.time()
    time_used = (end - start) / 3600.0
    logger.info(f'Done Training, Consumed {time_used:.2f} hours')
    logger.info(f'Final best accuracy: {best_acc:.5f}')

if __name__ == '__main__':
    main()