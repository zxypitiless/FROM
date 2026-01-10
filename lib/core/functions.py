import os
import time
import logging
import numpy as np

import torch
from tensorboardX import SummaryWriter

logger = logging.getLogger(__name__)

def train(train_loader, model, classifier, criterion, optimizer, epoch, tb_log_dir, config):
    model.train()
    time_curr = time.time()
    loss_display = 0.0
    loss_cls_dis = 0.0
    loss_pred_dis = 0.0

    # === 新增参数 ===
    # 默认每2000个batch保存一次，可通过配置覆盖
    save_interval = getattr(config.TRAIN, "SAVE_INTERVAL", 2000)
    max_keep = 3  # 只保留最近3个checkpoint
    time_tag = time.strftime("%Y-%m-%d-%H-%M", time.localtime())
    output_dir = os.path.join(config.TRAIN.OUTPUT_DIR, f"train_checkpoints/{time_tag}")
    os.makedirs(output_dir, exist_ok=True)

    # 检测设备
    device = next(model.parameters()).device
    
    # GPU缓存清理间隔（每N个batch清理一次）
    cache_clear_interval = 100  # 每100个batch清理一次GPU缓存
    
    logger.info(f'[Epoch {epoch}] Starting training, total batches: {len(train_loader)}')
    logger.info(f'[Epoch {epoch}] Device: {device}')
    if device.type == 'cuda':
        logger.info(f'[Epoch {epoch}] GPU cache will be cleared every {cache_clear_interval} batches')
    
    import time as time_module
    for batch_idx, data in enumerate(train_loader):
        batch_start_time = time_module.time()
        
        # 第一个batch时输出详细的调试信息
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] Loading first batch...')
        
        img, label, mask_label, imgPaths = data
        data_load_time = time_module.time() - batch_start_time
        
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] Data loaded! Shape: {img.shape}, Time: {data_load_time:.2f}s')
        elif batch_idx % 100 == 0 and data_load_time > 1.0:
            logger.warning(f'[Epoch {epoch}] Batch {batch_idx}: Data loading took {data_load_time:.2f}s (slow!)')
        
        step_start = time_module.time()

        img, label = img.to(device), label.to(device)
        mask_label = mask_label.to(device)
        
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] Data moved to device! Time: {time_module.time() - step_start:.2f}s')
            step_start = time_module.time()
            logger.info(f'[Epoch {epoch}] Starting model forward pass...')
        
        features = model(img)
        
        # 检查模型输出是否包含NaN或Inf
        skip_batch = False
        if isinstance(features, (list, tuple)):
            for i, feat in enumerate(features):
                if torch.isnan(feat).any() or torch.isinf(feat).any():
                    logger.warning(f'[Epoch {epoch}] Batch {batch_idx}: NaN or Inf found in model features[{i}], skipping this batch')
                    skip_batch = True
                    break
        else:
            if torch.isnan(features).any() or torch.isinf(features).any():
                logger.warning(f'[Epoch {epoch}] Batch {batch_idx}: NaN or Inf found in model features, skipping this batch')
                skip_batch = True
        
        if skip_batch:
            continue
        
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] Model forward pass completed! Time: {time_module.time() - step_start:.2f}s')
            step_start = time_module.time()

        # compute output
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] Computing classifier output...')
            step_start = time_module.time()
        
        if config.TRAIN.MODE == 'Clean' or config.TRAIN.MODE == 'Occ':
            feature = features[-1]
            output = classifier(feature, label)
            # 检查分类器输出
            if torch.isnan(output).any() or torch.isinf(output).any():
                logger.warning(f'[Epoch {epoch}] Batch {batch_idx}: NaN or Inf found in classifier output, skipping this batch')
                continue
            loss = criterion(output, label)

        elif config.TRAIN.MODE == 'Mask':
            output, loss, loss_cls, loss_pred, mask, preds = occ_train(
                features, label, mask_label, config, classifier, criterion)
            # 检查输出
            if torch.isnan(output).any() or torch.isinf(output).any():
                logger.warning(f'[Epoch {epoch}] Batch {batch_idx}: NaN or Inf found in output, skipping this batch')
                continue
        else:
            raise ValueError('Unknown training mode!')
        
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] Loss computed! Loss: {loss.item():.4f}, Time: {time_module.time() - step_start:.2f}s')
            step_start = time_module.time()

        # 检查loss是否为NaN或Inf
        if torch.isnan(loss) or torch.isinf(loss):
            logger.warning(f'[Epoch {epoch}] Batch {batch_idx}: Loss is NaN or Inf ({loss.item():.6f}), skipping this batch')
            continue
        
        loss_display += loss.item()
        if config.TRAIN.MODE == 'Mask':
            loss_cls_dis += loss_cls.item()
            loss_pred_dis += loss_pred.item()
        else:
            loss_cls_dis = 0
            loss_pred_dis = 0

        # compute gradient and do SGD step
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] Starting backward pass...')
            step_start = time_module.time()
        
        optimizer.zero_grad()
        
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] Optimizer zero_grad completed! Time: {time_module.time() - step_start:.2f}s')
            step_start = time_module.time()
            logger.info(f'[Epoch {epoch}] Starting loss.backward()...')
        
        loss.backward()
        
        # === ✅ 梯度裁剪：防止梯度爆炸 ===
        max_grad_norm = getattr(config.TRAIN, "MAX_GRAD_NORM", 1.0)  # 默认最大梯度范数为1.0
        if max_grad_norm > 0:
            # 获取所有参数的梯度并裁剪
            all_params = list(model.parameters()) + list(classifier.parameters())
            grad_norm = torch.nn.utils.clip_grad_norm_(all_params, max_grad_norm)
            
            # 检查梯度是否包含NaN或Inf
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                logger.warning(f'[Epoch {epoch}] Batch {batch_idx}: Gradient norm is NaN or Inf, skipping this batch')
                optimizer.zero_grad()  # 清除无效梯度
                continue
        
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] Backward pass completed! Time: {time_module.time() - step_start:.2f}s')
            step_start = time_module.time()
            logger.info(f'[Epoch {epoch}] Starting optimizer.step()...')
        
        optimizer.step()
        
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] Optimizer step completed! Time: {time_module.time() - step_start:.2f}s')
            step_start = time_module.time()

        iters = epoch * len(train_loader) + batch_idx
        
        # 第一个batch完成后立即输出日志，确认训练正在进行
        if batch_idx == 0:
            logger.info(f'[Epoch {epoch}] First batch completed! Loss: {loss.item():.4f}, Processing batch {batch_idx+1}/{len(train_loader)}...')
            logger.info(f'[Epoch {epoch}] Total time for first batch: {time_module.time() - time_curr:.2f}s')

        # === 打印日志 ===
        if iters % config.TRAIN.PRINT_FREQ == 0 and iters != 0:
            output = output.data.cpu().numpy()
            output = np.argmax(output, axis=1)
            label = label.data.cpu().numpy()
            acc = np.mean((output == label).astype(int))

            time_used = time.time() - time_curr
            if batch_idx < config.TRAIN.PRINT_FREQ:
                num_freq = batch_idx + 1
            else:
                num_freq = config.TRAIN.PRINT_FREQ
            speed = num_freq / time_used
            loss_display /= num_freq
            loss_cls_dis /= num_freq
            loss_pred_dis /= num_freq

            # 兼容DataParallel和普通模型
            if hasattr(classifier, 'module'):
                margin = classifier.module.m
                scale = classifier.module.s
            else:
                margin = classifier.m
                scale = classifier.s
            INFO = ' Margin: {:.2f}, Scale: {:.2f}'.format(margin, scale)
            logger.info(
                'Train Epoch: {} [{:03}/{} ({:.0f}%)]{:05}, Loss: {:.6f}, Acc: {:.4f}, Elapsed time: {:.4f}s, Batches/s {:.4f}'.format(
                    epoch, batch_idx, len(train_loader), 100. * batch_idx / len(train_loader),
                    iters, loss_display, acc, time_used, speed) + INFO)
            if config.TRAIN.MODE == 'Mask':
                logger.info('Cls Loss: {:.4f}; Pred Loss: {:.4f}*{}'.format(
                    loss_cls_dis, loss_pred_dis, config.LOSS.WEIGHT_PRED))
            with SummaryWriter(tb_log_dir) as sw:
                sw.add_scalar('TRAIN_LOSS', loss_display, iters)
                sw.add_scalar('TRAIN_ACC', acc, iters)
                if config.TRAIN.MODE == 'Mask':
                    sw.add_scalar('CLS_LOSS', loss_cls_dis, iters)
                    sw.add_scalar('PRED_LOSS', loss_pred_dis, iters)
            time_curr = time.time()
            loss_display = 0.0
            loss_cls_dis = 0.0
            loss_pred_dis = 0.0

        # === ✅ 定期清理GPU缓存 ===
        if device.type == 'cuda' and (batch_idx + 1) % cache_clear_interval == 0:
            torch.cuda.empty_cache()
            if (batch_idx + 1) % 500 == 0:  # 每500个batch输出一次清理信息
                logger.info(f'[Epoch {epoch}] GPU cache cleared at batch {batch_idx+1}')

        # === ✅ 新增：定期保存 checkpoint ===
        if (batch_idx + 1) % save_interval == 0:
            # 记录checkpoint保存开始时间，用于排除保存时间对训练速度统计的影响
            checkpoint_start_time = time.time()
            
            checkpoint_path = os.path.join(
                output_dir, f"checkpoint_epoch{epoch}_iter{batch_idx+1}.pth.tar"
            )
            torch.save({
                'epoch': epoch,
                'batch_idx': batch_idx + 1,
                'state_dict': model.state_dict(),
                'classifier_state': classifier.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, checkpoint_path)

            # === 自动清理旧文件 ===
            ckpts = sorted(
                [os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith(".pth.tar")],
                key=os.path.getmtime,
            )
            if len(ckpts) > max_keep:
                for old_ckpt in ckpts[:-max_keep]:
                    os.remove(old_ckpt)
                    print(f"🧹 Deleted old checkpoint: {old_ckpt}")
            
            # 保存checkpoint后也清理GPU缓存
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            # 计算checkpoint保存耗时并输出
            checkpoint_time = time.time() - checkpoint_start_time
            print(f"✅ [Auto-Save] Checkpoint saved: {checkpoint_path} (耗时: {checkpoint_time:.2f}s)")
            
            # 调整time_curr，排除checkpoint保存时间，避免影响后续速度统计
            time_curr += checkpoint_time

    # === ✅ 每个epoch结束强制保存一次 checkpoint ===
    epoch_ckpt_start_time = time.time()
    epoch_checkpoint_path = os.path.join(
        output_dir, f"checkpoint_epoch{epoch}_final.pth.tar"
    )
    torch.save({
        'epoch': epoch + 1,
        'batch_idx': len(train_loader),
        'state_dict': model.state_dict(),
        'classifier_state': classifier.state_dict(),
        'optimizer': optimizer.state_dict(),
    }, epoch_checkpoint_path)

    # 自动清理旧文件，保持最近max_keep个
    ckpts = sorted(
        [os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith(".pth.tar")],
        key=os.path.getmtime,
    )
    if len(ckpts) > max_keep:
        for old_ckpt in ckpts[:-max_keep]:
            os.remove(old_ckpt)
            print(f"🧹 Deleted old checkpoint: {old_ckpt}")
    
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    
    epoch_checkpoint_time = time.time() - epoch_ckpt_start_time
    print(f"✅ [Auto-Save] Epoch-end checkpoint saved: {epoch_checkpoint_path} (耗时: {epoch_checkpoint_time:.2f}s)")

def occ_train(features, label, mask_label, config, classifier, criterion):
    fc_mask, mask, vec, fc = features

    output = classifier(fc_mask, label)
    loss_cls = criterion(output, label)

    loss_pred = criterion(vec, mask_label)
    preds = vec.cpu().detach().numpy()
    preds = np.argmax(preds, axis=1)

    loss = loss_cls + config.LOSS.WEIGHT_PRED * loss_pred

    return output, loss, loss_cls, loss_pred, mask, preds

