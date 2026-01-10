import os
import time
import torch
import torchvision
import random
import socket
import logging
import numpy as np
import torch.distributed as dist
from pathlib import Path
from datetime import datetime
from lib.core.config import get_model_name

logger = logging.getLogger(__name__)

def mp_print(msg):
    if dist.get_rank() == 0:
        print(msg)

# ############## logger related ######################
def create_temp_logger():
    output_dir = 'temp'
    root_output_dir = Path(output_dir)
    # set up logger
    if not root_output_dir.exists():
        print('creating {}'.format(root_output_dir))
        root_output_dir.mkdir()

    final_output_dir = root_output_dir

    final_output_dir.mkdir(parents=True, exist_ok=True)

    time_str = time.strftime('%Y-%m-%d-%H-%M')
    log_file = '{}.log'.format(time_str)
    final_log_file = final_output_dir / log_file

    fmt = "[%(asctime)s] %(message)s"
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # add file handler to save the log to file
    fh = logging.FileHandler(final_log_file)
    fh.setFormatter(logging.Formatter(fmt))
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    # add console handler to output log on screen
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter(fmt))
    sh.setLevel(logging.INFO)
    logger.addHandler(sh)
    logger.propagate = False

    tensorboard_log_dir = root_output_dir / 'tensorboard'
    print('creating {}'.format(tensorboard_log_dir))
    tensorboard_log_dir.mkdir(parents=True, exist_ok=True)

    return logger, str(final_output_dir), str(tensorboard_log_dir)

def create_logger(cfg, cfg_name, phase='train'):
    root_output_dir = Path(cfg.TRAIN.OUTPUT_DIR)
    # set up logger
    if not root_output_dir.exists():
        print('creating {}'.format(root_output_dir))
        root_output_dir.mkdir()

    dataset = cfg.DATASET.TRAIN_DATASET
    model, _ = get_model_name(cfg)
    model += '-' + cfg.TRAIN.MODE
    cfg_name = os.path.basename(cfg_name).split('.')[0] 

    pretrained = 1 if cfg.NETWORK.PRETRAINED else 0
    flag = '-pattern_{}-weight_{}-lr_{}-optim_{}-pretrained_{}_factor_{}'.format(
        cfg.TRAIN.PATTERN, cfg.LOSS.WEIGHT_PRED, cfg.TRAIN.LR, cfg.TRAIN.OPTIMIZER, pretrained, cfg.NETWORK.FACTOR)
    cfg_name += flag

    final_output_dir = root_output_dir / dataset / model / cfg_name

    print('creating {}'.format(final_output_dir))
    final_output_dir.mkdir(parents=True, exist_ok=True)

    time_str = time.strftime('%Y-%m-%d-%H-%M')
    log_file = '{}_{}.log'.format(time_str, phase)
    final_log_file = final_output_dir / log_file

    fmt = "[%(asctime)s] %(message)s"
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # add file handler to save the log to file
    fh = logging.FileHandler(final_log_file)
    fh.setFormatter(logging.Formatter(fmt))
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    # add console handler to output log on screen
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter(fmt))
    sh.setLevel(logging.INFO)
    logger.addHandler(sh)
    logger.propagate = False

    tensorboard_file = 'tensorboard_{}'.format(time_str)
    tensorboard_log_dir = final_output_dir / tensorboard_file
    print('creating {}'.format(tensorboard_log_dir))
    tensorboard_log_dir.mkdir(parents=True, exist_ok=True)

    return logger, str(final_output_dir), str(tensorboard_log_dir)

# ############## logger related ######################


# ############## dir related ######################
def checkdir(path):
    dirname = os.path.dirname(path)

    if not os.path.exists(dirname):
        os.makedirs(dirname)

def create_dir(dir_name):
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)

# ############## dir related ######################

# ################ network training #############################
def get_run_name():
    """ A unique name for each run """
    return datetime.now().strftime(
        '%b%d-%H-%M-%S') + '_' + socket.gethostname()


# ################ network training #############################

# ################ save and load #############################

def save_ckpt(model, epoch, optimizer, save_name):
    """Save checkpoint""" 
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    
    torch.save({
        'epoch': epoch,
        # 'arch': self.model.__class__.__name__,
        'optim_state_dict': optimizer.state_dict(),
        'model_state_dict': model.state_dict()}, save_name)

def load_part_params(model, trained_params, ignore):
    params = model.state_dict()
    dict_params = dict(params)

    for n, p in trained_params.items():
        if n in dict_params and ignore not in n:
            dict_params[n].data.copy_(p.data)

    model.load_state_dict(dict_params, strict=False)
    return model

def load_pretrained(model, classifier, output_dir, filename='pretrained/model_p4_baseline_9938_8205_3610.pth.tar'):
    file = filename
    # file = file if os.path.isfile(file) else os.path.join('/apdcephfs/private_haiboqiu/results/occluded-face-recognition-latest/model/fpn/', 'model_p5_w1_9938_9063.pth.tar')
    if os.path.isfile(file):
        logger.info('load pretrained model from {}'.format(file))
        checkpoint = torch.load(file)
        model = load_part_params(model, checkpoint['state_dict'], 'regress')
        # model.load_state_dict(checkpoint['state_dict'], strict=True)
        # model.load_state_dict(checkpoint['state_dict'], strict=False)
        classifier.load_state_dict(checkpoint['classifier'])

        return model, classifier

    else:
        logger.info('no checkpoint found at {}'.format(file))
        return model, classifier

def load_checkpoint(model, optimizer, classifier, output_dir, filename='checkpoint.pth.tar', device=None, model_type=None):
    file = os.path.join(output_dir, filename)
    
    # 如果指定的文件不存在，尝试查找最新的checkpoint
    if not os.path.isfile(file):
        # 首先尝试在output_dir中查找checkpoint.pth.tar
        checkpoint_file = os.path.join(output_dir, 'checkpoint.pth.tar')
        if os.path.isfile(checkpoint_file):
            file = checkpoint_file
            logger.info(f'Found checkpoint.pth.tar in output directory')
        else:
            # 尝试在train_checkpoints目录中查找最新的checkpoint
            # 方法1: 从output_dir向上查找output目录
            current_dir = output_dir
            for _ in range(4):  # 最多向上4层
                current_dir = os.path.dirname(current_dir)
                train_checkpoints_dir = os.path.join(current_dir, 'train_checkpoints')
                if os.path.exists(train_checkpoints_dir):
                    break
            
            # 方法2: 如果方法1失败，尝试从当前工作目录查找
            if not os.path.exists(train_checkpoints_dir):
                cwd = os.getcwd()
                # 尝试在cwd/output/train_checkpoints
                train_checkpoints_dir = os.path.join(cwd, 'output', 'train_checkpoints')
            
            if os.path.exists(train_checkpoints_dir):
                # 查找所有checkpoint文件，并检查模型类型匹配
                all_checkpoints = []
                for root, dirs, files in os.walk(train_checkpoints_dir):
                    for f in files:
                        if f.endswith('.pth.tar') and 'checkpoint' in f:
                            full_path = os.path.join(root, f)
                            # 如果指定了model_type，先检查checkpoint的model_type是否匹配
                            if model_type is not None:
                                try:
                                    # 快速加载checkpoint的元数据（不加载完整权重）
                                    checkpoint_meta = torch.load(full_path, map_location='cpu', weights_only=False)
                                    checkpoint_model_type = checkpoint_meta.get('model_type', None)
                                    # 只加载有model_type且与当前模型类型匹配的checkpoint
                                    # 跳过没有model_type的旧checkpoint，避免加载错误的模型
                                    if checkpoint_model_type is not None and checkpoint_model_type == model_type:
                                        all_checkpoints.append((full_path, os.path.getmtime(full_path)))
                                    elif checkpoint_model_type is None:
                                        logger.debug(f'Skipping checkpoint {full_path}: no model_type field (old checkpoint format)')
                                    else:
                                        logger.debug(f'Skipping checkpoint {full_path}: model type mismatch (checkpoint: {checkpoint_model_type}, current: {model_type})')
                                except Exception as e:
                                    # 如果加载失败，跳过这个checkpoint
                                    logger.debug(f'Failed to check checkpoint {full_path}: {e}')
                                    continue
                            else:
                                # 如果没有指定model_type，直接加入候选列表
                                all_checkpoints.append((full_path, os.path.getmtime(full_path)))
                
                if all_checkpoints:
                    # 按修改时间排序，取最新的匹配的checkpoint
                    all_checkpoints.sort(key=lambda x: x[1], reverse=True)
                    file = all_checkpoints[0][0]
                    logger.info(f'Found latest checkpoint in train_checkpoints (matching model type): {file}')
                elif model_type is not None:
                    # 如果指定了model_type但没有找到匹配的checkpoint，记录信息
                    logger.info(f'No checkpoint found in train_checkpoints matching model type "{model_type}", starting training from scratch')
    
    if os.path.isfile(file):
        checkpoint = torch.load(file, weights_only=False)
        
        # 检查模型类型是否匹配
        checkpoint_model_type = checkpoint.get('model_type', None)
        if model_type is not None:
            if checkpoint_model_type is not None:
                # checkpoint 有 model_type，检查是否匹配
                if checkpoint_model_type != model_type:
                    logger.warning(f'Checkpoint model type mismatch: checkpoint has "{checkpoint_model_type}", current model is "{model_type}"')
                    logger.warning(f'Skipping checkpoint loading, starting training from scratch')
                    return 0, model, optimizer, classifier
        
        start_epoch = checkpoint.get('epoch', 0)
        
        # 尝试加载模型权重，如果出现结构不匹配，说明不兼容
        model_loaded = False
        try:
            # 兼容DataParallel和普通模型
            if hasattr(model, 'module'):
                result = model.module.load_state_dict(checkpoint['state_dict'], strict=False)
            else:
                result = model.load_state_dict(checkpoint['state_dict'], strict=False)
            
            # 检查加载结果，如果有太多层不匹配，说明模型结构不兼容
            missing_keys = result.missing_keys if hasattr(result, 'missing_keys') else []
            unexpected_keys = result.unexpected_keys if hasattr(result, 'unexpected_keys') else []
            
            # 如果缺失的关键层太多（超过总层数的30%），认为不兼容
            total_keys = len(checkpoint['state_dict'])
            if total_keys > 0 and len(missing_keys) > total_keys * 0.3:
                logger.warning(f'Too many missing keys ({len(missing_keys)}/{total_keys}), checkpoint appears incompatible')
                logger.warning(f'Current model type: "{model_type}", checkpoint model type: "{checkpoint_model_type}"')
                logger.warning(f'Skipping checkpoint loading, starting training from scratch')
                return 0, model, optimizer, classifier
            
            model_loaded = True
        except RuntimeError as e:
            # 捕获 size mismatch 错误（即使使用 strict=False，某些情况下仍可能抛出异常）
            error_msg = str(e).lower()
            if 'size mismatch' in error_msg or 'shape' in error_msg:
                if checkpoint_model_type is None and model_type is not None:
                    # 旧 checkpoint 没有 model_type，但结构不匹配
                    logger.warning(f'Checkpoint structure mismatch detected (old checkpoint without model_type)')
                    logger.warning(f'Current model type: "{model_type}", checkpoint appears to be from a different model')
                else:
                    # 新 checkpoint 但结构不匹配（理论上不应该发生，因为已经检查了 model_type）
                    logger.warning(f'Checkpoint structure mismatch detected')
                    logger.warning(f'Checkpoint model type: "{checkpoint_model_type}", current model type: "{model_type}"')
                logger.warning(f'Skipping checkpoint loading, starting training from scratch')
                return 0, model, optimizer, classifier
            else:
                # 其他 RuntimeError，重新抛出
                raise
        
        # 如果checkpoint中有optimizer和classifier，则加载
        # 注意：如果模型结构不匹配，优化器和分类器状态也可能不匹配，需要捕获错误
        if 'optimizer' in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint['optimizer'])
                # 将优化器状态中的张量移动到正确的设备
                if device is not None:
                    for state in optimizer.state.values():
                        for k, v in state.items():
                            if isinstance(v, torch.Tensor):
                                state[k] = v.to(device)
            except (ValueError, KeyError, RuntimeError) as e:
                logger.warning(f'Failed to load optimizer state: {str(e)}')
                logger.warning(f'Optimizer state may be incompatible with current model, starting with fresh optimizer state')
        if 'classifier' in checkpoint:
            try:
                if hasattr(classifier, 'module'):
                    classifier.module.load_state_dict(checkpoint['classifier'], strict=False)
                else:
                    classifier.load_state_dict(checkpoint['classifier'], strict=False)
            except (RuntimeError, KeyError) as e:
                logger.warning(f'Failed to load classifier state: {str(e)}')
                logger.warning(f'Classifier state may be incompatible with current model, starting with fresh classifier')
        elif 'classifier_state' in checkpoint:
            # 兼容不同的key名称
            try:
                if hasattr(classifier, 'module'):
                    classifier.module.load_state_dict(checkpoint['classifier_state'], strict=False)
                else:
                    classifier.load_state_dict(checkpoint['classifier_state'], strict=False)
            except (RuntimeError, KeyError) as e:
                logger.warning(f'Failed to load classifier state: {str(e)}')
                logger.warning(f'Classifier state may be incompatible with current model, starting with fresh classifier')
        
        logger.info('load checkpoint {} (epoch {})'
              .format(file, start_epoch))

        return start_epoch, model, optimizer, classifier

    else:
        logger.info('no checkpoint found at {}'.format(file))
        return 0, model, optimizer, classifier

def save_checkpoint(states, is_best, output_dir,
                    filename='checkpoint.pth.tar'):
    torch.save(states, os.path.join(output_dir, filename))
    if is_best and 'state_dict' in states:
        state_info = {'state_dict': states['state_dict'],
                      'classifier': states['classifier']}
        torch.save(state_info, os.path.join(output_dir, 'model_best.pth.tar'))

# ################ save and load #############################


# ############### mask and grid related #####################
def occlist_reader(fileList):
    occList = []
    with open(fileList, 'r') as file:
        for line in file.readlines():
            occPath = line.strip()
            occList.append(occPath)
    return occList

occ_classes = ['book_cover', 'cup', 'eye_mask', 'eyeglasses', 'hand',
           'mouth_mask', 'phone', 'scarf', 'sunglasses']
occ_mapping = {v:(i+1) for v, i in zip(occ_classes, range(len(occ_classes)))}

def occlist_reader_ignore(fileList, idx=0):
    # idx in [0, 1, 2]
    occList = []
    if idx == -1:
        ignores = []
    else:
        ignores = occ_classes[3*idx:3*(idx+1)]

    with open(fileList, 'r') as file:
        for line in file.readlines():
            occPath = line.strip()
            if occPath.split('/')[0] not in ignores:
                occList.append(occPath)
    return occList

def get_occ_type(path):
    cls = os.path.dirname(path)
    if cls in occ_mapping:
        occ_type = occ_mapping[cls]
        return occ_type
    else:
        raise ValueError('unknown occ classes')

def occluded_image_bound(img, occ):
    W, H = img.size
    occ_w, occ_h = occ.size

    new_w, new_h = min(W-1, occ_w), min(H-1, occ_h)
    occ = occ.resize((new_w, new_h))
    
    # in order to the occ within the image, 
    # the random region (for occ left upper point) should be (0, 0, W-new_w, H-new_h)
    x = random.choice(range(0, W-new_w))
    y = random.choice(range(0, H-new_h))
    
    # occlude the img
    box = (x, y, x+new_w, y+new_h)
    img.paste(occ, box)
    
    # cal the corresponding mask
    mask = np.zeros((H, W))
    mask[y:y+new_h, x:x+new_w] = 1.0
    return img, mask

def occluded_image_bound_factor(img, occ, factor=1.0):
    W, H = img.size
    occ_w, occ_h = occ.size

    new_w, new_h = min(W-1, int(factor * occ_w)), min(H-1, int(factor * occ_h))
    occ = occ.resize((new_w, new_h))
    
    # in order to the occ within the image, 
    # the random region (for occ left upper point) should be (0, 0, W-new_w, H-new_h)
    x = random.choice(range(0, W-new_w))
    y = random.choice(range(0, H-new_h))
    
    # occlude the img
    box = (x, y, x+new_w, y+new_h)
    img.paste(occ, box)
    
    # cal the corresponding mask
    mask = np.zeros((H, W))
    mask[y:y+new_h, x:x+new_w] = 1.0
    ratio = (new_h * new_w) / float(H * W)
    return img, mask, ratio

def occluded_image(img, occ):
    W, H = img.size
    occ_w, occ_h = occ.size

    new_w, new_h = min(W-1, occ_w), min(H-1, occ_h)
    occ = occ.resize((new_w, new_h))

    center_x = random.choice(range(0, W))
    center_y = random.choice(range(0, H))
    
    # x = random.choice(range(0, W-new_w))
    # y = random.choice(range(0, H-new_h))
    start_x = center_x - new_w // 2
    start_y = center_y - new_h // 2
    
    end_x = center_x + (new_w + 1) // 2
    end_y = center_y + (new_h + 1) // 2
    # occlude the img
    # box = (x, y, x+new_w, y+new_h)
    box = (start_x, start_y, end_x, end_y)
    img.paste(occ, box)
    
    # cal the corresponding mask
    start_x = max(start_x, 0)
    start_y = max(start_y, 0)
    end_x = min(W-1, end_x)
    end_y = min(H-1, end_y)
    mask = np.zeros((H, W))
    mask[start_y:end_y, start_x:end_x] = 1.0
    return img, mask

def occluded_image_ratio(img, occ, factor=1.0):
    W, H = img.size
    occ_w, occ_h = occ.size

    new_w, new_h = min(W-1, int(factor * occ_w)), min(H-1, int(factor * occ_h))
    occ = occ.resize((new_w, new_h))

    center_x = random.choice(range(0, W))
    center_y = random.choice(range(0, H))
    
    start_x = center_x - new_w // 2
    start_y = center_y - new_h // 2
    
    end_x = center_x + (new_w + 1) // 2
    end_y = center_y + (new_h + 1) // 2
    # occlude the img
    # box = (x, y, x+new_w, y+new_h)
    box = (start_x, start_y, end_x, end_y)
    img.paste(occ, box)
    
    # cal the corresponding mask
    start_x = max(start_x, 0)
    start_y = max(start_y, 0)
    end_x = min(W-1, end_x)
    end_y = min(H-1, end_y)
    mask = np.zeros((H, W))
    mask[start_y:end_y, start_x:end_x] = 1.0

    ratio = ((end_y - start_y) * (end_x - start_x)) / float(H * W)

    return img, mask, ratio


def occluded_image_center(img, occ, center):
    W, H = img.size
    occ_w, occ_h = occ.size

    new_w, new_h = min(W-1, occ_w), min(H-1, occ_h)
    occ = occ.resize((new_w, new_h))

    center_x, center_y = center
    
    start_x = center_x - new_w // 2
    start_y = center_y - new_h // 2
    
    end_x = center_x + (new_w + 1) // 2
    end_y = center_y + (new_h + 1) // 2
    # occlude the img
    # box = (x, y, x+new_w, y+new_h)
    box = (start_x, start_y, end_x, end_y)
    img.paste(occ, box)
    
    # cal the corresponding mask
    start_x = max(start_x, 0)
    start_y = max(start_y, 0)
    end_x = min(W-1, end_x)
    end_y = min(H-1, end_y)
    mask = np.zeros((H, W))
    mask[start_y:end_y, start_x:end_x] = 1.0
    return img, mask

def occluded_image_box(img, occ, box):
    W, H = img.size
    occ_w, occ_h = box[2]-box[0], box[3]-box[1]

    new_w, new_h = min(W-1, occ_w), min(H-1, occ_h)
    occ = occ.resize((new_w, new_h))

    # occlude the img
    # box = (x, y, x+new_w, y+new_h)
    img.paste(occ, box)
    start_x, start_y, end_x, end_y = box
    
    # cal the corresponding mask
    start_x = max(start_x, 0)
    start_y = max(start_y, 0)
    end_x = min(W-1, end_x)
    end_y = min(H-1, end_y)
    mask = np.zeros((H, W))
    mask[start_y:end_y, start_x:end_x] = 1.0
    ratio = ((end_y - start_y) * (end_x - start_x)) / float(H * W)
    return img, mask, ratio

def get_grids(H, W, N):
    grid_ori = np.zeros((H, W))

    x_axis = np.linspace(0, W, N+1, True, dtype=int)
    y_axis = np.linspace(0, H, N+1, True, dtype=int)

    vertex_set = []
    for y in y_axis:
        for x in x_axis:
            vertex_set.append((y, x))

    grids = [grid_ori]
    for start in vertex_set:
        for end in vertex_set:
            if end[0] > start[0] and end[1] > start[1]:
                grid = grid_ori.copy()
                grid[start[0]:end[0], start[1]:end[1]] = 1.0
                grids.append(grid)
    return grids

def cal_IoU(mask1, mask2):
    inter = np.sum(mask1 * mask2)
    union = np.sum(np.clip(mask1 + mask2, 0, 1)) + 1e-10
    return inter / union

def cal_similarity_label(grids, mask):
    scores = []
    for i, grid in enumerate(grids):
        score = cal_IoU(grid, mask)
        scores.append(score)
    occ_label = np.argmax(scores)
    return occ_label

def soft_binary(mask, thres=0.25):
    N, C, H, W = mask.size()
    mask_flat = mask.reshape(N, C*H*W)

    value, index = mask_flat.sort()
    thres_array = value[:, int(thres*C*H*W)]

    ones = torch.ones_like(mask)
    thres_array = ones.permute(1, 2, 3, 0) * thres_array
    thres_array = thres_array.permute(3, 0, 1, 2)

    assert thres_array.size() == mask.size()
    zeros = torch.zeros_like(mask)
    mask = torch.where(mask > thres_array, mask, zeros)
    return mask

# ############### mask and grid related #####################

if __name__ == '__main__':
    img_size = (112, 96)
    row = 4
    grids = get_grids(*img_size, row)
