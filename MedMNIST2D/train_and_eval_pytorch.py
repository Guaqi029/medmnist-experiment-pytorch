import argparse
import os
import time
from collections import OrderedDict, defaultdict  # 修复1：添加 defaultdict
from copy import deepcopy

import medmnist
import numpy as np
import PIL
import psutil  # 修复2：添加 psutil 模块
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
from medmnist import INFO, Evaluator
from models import ResNet18, ResNet50
from tensorboardX import SummaryWriter
from torchvision.models import resnet18, resnet50
from tqdm import trange


def main(data_flag, output_root, num_epochs, gpu_ids, batch_size, size, download, model_flag, resize, as_rgb, model_path, run):
    """
    主函数：训练和测试MedMNIST数据集上的ResNet模型
    
    Args:
        data_flag: 数据集标识符
        output_root: 输出根目录
        num_epochs: 训练轮数
        gpu_ids: 使用的GPU ID列表
        batch_size: 批量大小
        size: 图像尺寸
        download: 是否下载数据集
        model_flag: 模型类型(resnet18或resnet50)
        resize: 是否调整图像大小
        as_rgb: 是否将灰度图转换为RGB
        model_path: 预训练模型路径
        run: 运行标识符
    """

    # 设置学习率和学习率调度参数
    lr = 0.001
    gamma=0.1  # 学习率衰减因子
    milestones = [0.5 * num_epochs, 0.75 * num_epochs]  # 学习率衰减的节点

    # 获取数据集信息
    info = INFO[data_flag]
    task = info['task']  # 获取任务类型（分类或多标签分类）
    n_channels = 3 if as_rgb else info['n_channels']  # 确定输入通道数
    n_classes = len(info['label'])  # 获取类别数

    # 获取数据集类
    DataClass = getattr(medmnist, info['python_class'])

    # 解析GPU ID字符串
    str_ids = gpu_ids.split(',')
    gpu_ids = []
    for str_id in str_ids:
        id = int(str_id)
        if id >= 0:
            gpu_ids.append(id)
    # 设置可见的GPU设备
    if len(gpu_ids) > 0:
        os.environ["CUDA_VISIBLE_DEVICES"]=str(gpu_ids[0])

    # # 设置设备（CPU或GPU）
    # device = torch.device('cuda:{}'.format(gpu_ids[0])) if gpu_ids else torch.device('cpu') 
    # 强制设置设备为 CPU
    device = torch.device('cpu')    

    # 创建输出目录，包含数据集名和时间戳
    output_root = os.path.join(output_root, data_flag, time.strftime("%y%m%d_%H%M%S"))
    if not os.path.exists(output_root):
        os.makedirs(output_root)

    print('==> 准备数据...')

    # 定义数据预处理转换
    if resize:
        # 如果需要调整大小
        data_transform = transforms.Compose(
            [transforms.Resize((224, 224), interpolation=PIL.Image.NEAREST),  # 调整图像大小到224x224
            transforms.ToTensor(),  # 转换为张量
            transforms.Normalize(mean=[.5], std=[.5])])  # 标准化
    else:
        # 不调整大小
        data_transform = transforms.Compose(
            [transforms.ToTensor(),  # 转换为张量
            transforms.Normalize(mean=[.5], std=[.5])])  # 标准化
     
    # 创建数据集实例
    train_dataset = DataClass(split='train', transform=data_transform, download=download, as_rgb=as_rgb, size=size)
    val_dataset = DataClass(split='val', transform=data_transform, download=download, as_rgb=as_rgb, size=size)
    test_dataset = DataClass(split='test', transform=data_transform, download=download, as_rgb=as_rgb, size=size)

    # 进行详细的内存分析
    datasets_dict = {
        'train': train_dataset,
        'val': val_dataset,
        'test': test_dataset
    }
    memory_results = detailed_memory_analysis(datasets_dict)
    
    # 创建数据加载器
    train_loader = data.DataLoader(dataset=train_dataset,
                                batch_size=batch_size,
                                shuffle=True)  # 训练集打乱顺序
    # 评估模型性能
    train_loader_at_eval = data.DataLoader(dataset=train_dataset,
                                batch_size=batch_size,
                                shuffle=False)  # 评估时不需要打乱
    # 评估模型性能和调整超参数
    val_loader = data.DataLoader(dataset=val_dataset,
                                batch_size=batch_size,
                                shuffle=False)
    # 最终评估模型性能
    test_loader = data.DataLoader(dataset=test_dataset,
                                batch_size=batch_size,
                                shuffle=False)

    print('==> 构建和训练模型...')
    
    # 根据模型标志选择模型
    if model_flag == 'resnet18':
        # 如果需要调整大小，使用torchvision的resnet18；否则使用自定义的ResNet18
        model =  resnet18(pretrained=False, num_classes=n_classes) if resize else ResNet18(in_channels=n_channels, num_classes=n_classes)
    elif model_flag == 'resnet50':
        # 类似地，根据是否调整大小选择resnet50实现
        model =  resnet50(pretrained=False, num_classes=n_classes) if resize else ResNet50(in_channels=n_channels, num_classes=n_classes)
    else:
        raise NotImplementedError  # 不支持的模型类型

    # 将模型移动到指定设备
    model = model.to(device)

    # 创建评估器
    train_evaluator = medmnist.Evaluator(data_flag, 'train', size=size)
    val_evaluator = medmnist.Evaluator(data_flag, 'val', size=size)
    test_evaluator = medmnist.Evaluator(data_flag, 'test', size=size)

    # 根据任务类型选择损失函数
    if task == "multi-label, binary-class":
        criterion = nn.BCEWithLogitsLoss()  # 多标签二元分类使用带Sigmoid的二元交叉熵损失
    else:
        criterion = nn.CrossEntropyLoss()  # 多类分类使用交叉熵损失

    # 如果提供了预训练模型路径，则加载模型并评估
    if model_path is not None:
        model.load_state_dict(torch.load(model_path, map_location=device)['net'], strict=True)
        train_metrics = test(model, train_evaluator, train_loader_at_eval, task, criterion, device, run, output_root)
        val_metrics = test(model, val_evaluator, val_loader, task, criterion, device, run, output_root)
        test_metrics = test(model, test_evaluator, test_loader, task, criterion, device, run, output_root)

        # 打印评估结果
        print('train  auc: %.5f  acc: %.5f\n' % (train_metrics[1], train_metrics[2]) + \
              'val  auc: %.5f  acc: %.5f\n' % (val_metrics[1], val_metrics[2]) + \
              'test  auc: %.5f  acc: %.5f\n' % (test_metrics[1], test_metrics[2]))

    # 如果训练轮数为0，只进行模型评估，不训练
    if num_epochs == 0:
        return

    # 设置优化器和学习率调度器
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    # 定义日志指标
    logs = ['loss', 'auc', 'acc']
    train_logs = ['train_'+log for log in logs]
    val_logs = ['val_'+log for log in logs]
    test_logs = ['test_'+log for log in logs]
    log_dict = OrderedDict.fromkeys(train_logs+val_logs+test_logs, 0)
    
    # 创建TensorBoard写入器
    writer = SummaryWriter(log_dir=os.path.join(output_root, 'Tensorboard_Results'))

    best_auc = 0  # 记录最佳验证AUC
    best_epoch = 0  # 记录最佳轮次
    best_model = deepcopy(model)  # 保存最佳模型

    global iteration
    iteration = 0
    
    # 开始训练循环
    for epoch in trange(num_epochs):        
        # 训练一个epoch
        train_loss = train(model, train_loader, task, criterion, optimizer, device, writer)
        
        #  监控训练状态与诊断问题，可以画出损失曲线，精确度，AUC曲线等
        # 在训练集、验证集和测试集上评估模型
        train_metrics = test(model, train_evaluator, train_loader_at_eval, task, criterion, device, run)
        val_metrics = test(model, val_evaluator, val_loader, task, criterion, device, run)
        test_metrics = test(model, test_evaluator, test_loader, task, criterion, device, run)
        
        # 更新学习率
        scheduler.step()
        
        # 记录各种指标
        for i, key in enumerate(train_logs):
            log_dict[key] = train_metrics[i]
        for i, key in enumerate(val_logs):
            log_dict[key] = val_metrics[i]
        for i, key in enumerate(test_logs):
            log_dict[key] = test_metrics[i]

        # 将指标写入TensorBoard
        for key, value in log_dict.items():
            writer.add_scalar(key, value, epoch)
            
        # 记录最佳模型
        cur_auc = val_metrics[1]
        if cur_auc > best_auc:
            best_epoch = epoch
            best_auc = cur_auc
            best_model = deepcopy(model)
            print('cur_best_auc:', best_auc)
            print('cur_best_epoch', best_epoch)

    # 保存最佳模型
    state = {
        'net': best_model.state_dict(),
    }

    path = os.path.join(output_root, 'best_model.pth')
    torch.save(state, path)

    # 使用最佳模型进行最终评估
    train_metrics = test(best_model, train_evaluator, train_loader_at_eval, task, criterion, device, run, output_root)
    val_metrics = test(best_model, val_evaluator, val_loader, task, criterion, device, run, output_root)
    test_metrics = test(best_model, test_evaluator, test_loader, task, criterion, device, run, output_root)

    # 格式化输出结果
    train_log = 'train  auc: %.5f  acc: %.5f\n' % (train_metrics[1], train_metrics[2])
    val_log = 'val  auc: %.5f  acc: %.5f\n' % (val_metrics[1], val_metrics[2])
    test_log = 'test  auc: %.5f  acc: %.5f\n' % (test_metrics[1], test_metrics[2])

    log = '%s\n' % (data_flag) + train_log + val_log + test_log
    print(log)
            
    # 将结果保存到日志文件
    with open(os.path.join(output_root, '%s_log.txt' % (data_flag)), 'a') as f:
        f.write(log)  
            
    # 关闭TensorBoard写入器
    writer.close()


def train(model, train_loader, task, criterion, optimizer, device, writer):
    """
    训练函数：在训练集上训练一个epoch
    
    Args:
        model: 要训练的模型
        train_loader: 训练数据加载器
        task: 任务类型
        criterion: 损失函数
        optimizer: 优化器
        device: 计算设备
        writer: TensorBoard写入器
        
    Returns:
        epoch_loss: 一个epoch的平均损失
    """
    total_loss = []
    global iteration

    # 设置模型为训练模式
    model.train()
    # 遍历训练数据
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        optimizer.zero_grad()  # 清零梯度
        outputs = model(inputs.to(device))  # 前向传播

        # 根据任务类型计算损失
        if task == 'multi-label, binary-class':
            targets = targets.to(torch.float32).to(device)
            loss = criterion(outputs, targets)
        else:
            targets = torch.squeeze(targets, 1).long().to(device)
            loss = criterion(outputs, targets)

        total_loss.append(loss.item())  # 记录损失
        writer.add_scalar('train_loss_logs', loss.item(), iteration)  # 写入TensorBoard
        iteration += 1  # 更新迭代次数

        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
    
    # 计算epoch的平均损失
    epoch_loss = sum(total_loss)/len(total_loss)
    return epoch_loss


def test(model, evaluator, data_loader, task, criterion, device, run, save_folder=None):
    """
    测试函数：在给定数据集上评估模型
    
    Args:
        model: 要评估的模型
        evaluator: 评估器
        data_loader: 数据加载器
        task: 任务类型
        criterion: 损失函数
        device: 计算设备
        run: 运行标识符
        save_folder: 保存结果的文件夹
        
    Returns:
        [test_loss, auc, acc]: 测试损失、AUC和准确率
    """

    # 设置模型为评估模式
    model.eval()
    
    total_loss = []
    y_score = torch.tensor([]).to(device)  # 存储模型预测分数

    # 不计算梯度的情况下进行评估
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(data_loader):
            outputs = model(inputs.to(device))  # 前向传播
            
            # 根据任务类型计算损失和应用适当的激活函数
            if task == 'multi-label, binary-class':
                targets = targets.to(torch.float32).to(device)
                loss = criterion(outputs, targets)
                m = nn.Sigmoid()  # 多标签分类使用Sigmoid激活
                outputs = m(outputs).to(device)
            else:
                targets = torch.squeeze(targets, 1).long().to(device)
                loss = criterion(outputs, targets)
                m = nn.Softmax(dim=1)  # 多类分类使用Softmax激活
                outputs = m(outputs).to(device)
                targets = targets.float().resize_(len(targets), 1)

            total_loss.append(loss.item())
            y_score = torch.cat((y_score, outputs), 0)  # 合并预测结果

        # 将预测结果转移到CPU并转换为numpy数组
        y_score = y_score.detach().cpu().numpy()
        # 使用评估器计算AUC和准确率
        auc, acc = evaluator.evaluate(y_score, save_folder, run)
        
        # 计算测试集平均损失
        test_loss = sum(total_loss) / len(total_loss)

        return [test_loss, auc, acc]

def detailed_memory_analysis(datasets_dict):
    """
    对数据集进行详细的内存分析
    :param datasets_dict: 包含数据集的字典，例如 {'train': train_dataset, 'val': val_dataset, 'test': test_dataset}
    """
    # 获取当前进程的内存使用情况
    process = psutil.Process(os.getpid())
    initial_memory = process.memory_info().rss / (1024 * 1024)
    
    print(f"\n===== 数据集内存占用分析 =====")
    print(f"初始内存使用: {initial_memory:.2f} MB\n")
    
    total_memory = 0
    results = defaultdict(dict)
    
    for split_name, dataset in datasets_dict.items():
        print(f"=== 分析 {split_name} 数据集 ===")
        
        # 获取基本信息
        if hasattr(dataset, 'images'):
            images = dataset.images
            labels = dataset.labels
        else:
            # 如果没有直接的images和labels属性，则通过迭代获取
            images = []
            labels = []
            for img, lbl in dataset:
                images.append(img)
                labels.append(lbl)
            images = np.array(images)
            labels = np.array(labels)
        
        # 计算内存占用
        images_memory = images.nbytes / (1024 * 1024)
        labels_memory = labels.nbytes / (1024 * 1024)
        split_memory = images_memory + labels_memory
        
        # 保存结果
        results[split_name]['images_memory_mb'] = images_memory
        results[split_name]['labels_memory_mb'] = labels_memory
        results[split_name]['total_memory_mb'] = split_memory
        results[split_name]['images_shape'] = images.shape
        results[split_name]['labels_shape'] = labels.shape
        results[split_name]['images_dtype'] = str(images.dtype)
        results[split_name]['labels_dtype'] = str(labels.dtype)
        
        # 打印信息
        print(f"图像数组形状: {images.shape}")
        print(f"图像数据类型: {images.dtype}")
        print(f"图像内存占用: {images_memory:.2f} MB")
        print("")
        print(f"标签数组形状: {labels.shape}")
        print(f"标签数据类型: {labels.dtype}")
        print(f"标签内存占用: {labels_memory:.2f} MB")
        print("")
        print(f"{split_name}数据集总内存: {split_memory:.2f} MB")
        print("")
        
        total_memory += split_memory
    
    # 打印总结
    print("===== 总结 =====")
    print(f"所有数据集总内存占用: {total_memory:.2f} MB ({total_memory/1024:.2f} GB)")
    
    # 获取加载数据集后的内存使用
    current_memory = process.memory_info().rss / (1024 * 1024)
    memory_increase = current_memory - initial_memory
    
    print(f"\n内存使用变化:")
    print(f"  初始内存: {initial_memory:.2f} MB")
    print(f"  当前内存: {current_memory:.2f} MB")
    print(f"  内存增加: {memory_increase:.2f} MB")
    print(f"  理论数据集内存: {total_memory:.2f} MB")
    print(f"  差异 (系统开销): {memory_increase - total_memory:.2f} MB")
    
    # 系统内存信息
    system_memory = psutil.virtual_memory()
    print(f"\n系统内存信息:")
    print(f"  总内存: {system_memory.total / (1024*1024*1024):.2f} GB")
    print(f"  可用内存: {system_memory.available / (1024*1024*1024):.2f} GB")
    print(f"  内存使用率: {system_memory.percent}%")
    
    return results

if __name__ == '__main__':
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(
        description='RUN Baseline model of MedMNIST2D')

    # 添加各种命令行参数
    parser.add_argument('--data_flag',
                        default='pathmnist',
                        type=str)
    parser.add_argument('--output_root',
                        default='./output',
                        help='output root, where to save models and results',
                        type=str)
    parser.add_argument('--num_epochs',
                        default=100,
                        help='num of epochs of training, the script would only test model if set num_epochs to 0',
                        type=int)
    parser.add_argument('--size',
                        default=28,
                        help='the image size of the dataset, 28 or 64 or 128 or 224, default=28',
                        type=int)
    parser.add_argument('--gpu_ids',
                        default='0',
                        type=str)
    parser.add_argument('--batch_size',
                        default=128,
                        type=int)
    parser.add_argument('--download',
                        action="store_true")
    parser.add_argument('--resize',
                        help='resize images of size 28x28 to 224x224',
                        action="store_true")
    parser.add_argument('--as_rgb',
                        help='convert the grayscale image to RGB',
                        action="store_true")
    parser.add_argument('--model_path',
                        default=None,
                        help='root of the pretrained model to test',
                        type=str)
    parser.add_argument('--model_flag',
                        default='resnet18',
                        help='choose backbone from resnet18, resnet50',
                        type=str)
    parser.add_argument('--run',
                        default='model1',
                        help='to name a standard evaluation csv file, named as {flag}_{split}_[AUC]{auc:.3f}_[ACC]{acc:.3f}@{run}.csv',
                        type=str)


    # 解析命令行参数
    args = parser.parse_args()
    data_flag = args.data_flag
    output_root = args.output_root
    num_epochs = args.num_epochs
    size = args.size
    gpu_ids = args.gpu_ids
    batch_size = args.batch_size
    download = args.download
    model_flag = args.model_flag
    resize = args.resize
    as_rgb = args.as_rgb
    model_path = args.model_path
    run = args.run
    
    # 调用主函数
    main(data_flag, output_root, num_epochs, gpu_ids, batch_size, size, download, model_flag, resize, as_rgb, model_path, run)
