import argparse
import os
import time

import autokeras as ak
import kerastuner
import medmnist
import numpy as np
import tensorflow as tf
from medmnist import INFO, Evaluator
from medmnist.info import DEFAULT_ROOT
from tensorflow.keras.models import load_model


def main(data_flag, num_trials, input_root, output_root, gpu_ids, run, model_path):
    # 设置CUDA设备顺序和可见的GPU设备
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID" 
    os.environ["CUDA_VISIBLE_DEVICES"]=str(gpu_ids)

    # 获取指定数据集的信息
    info = INFO[data_flag]
    task = info['task']
    # 初始化数据集，自动下载训练集（如果需要）
    _ = getattr(medmnist, INFO[data_flag]['python_class'])(
            split="train", root=input_root, download=True)

    # 创建输出目录路径，包含数据集标志和当前时间戳
    output_root = os.path.join(output_root, data_flag, time.strftime("%y%m%d_%H%M%S"))
    # 如果输出目录不存在，则创建它
    if not os.path.isdir(output_root):
        os.makedirs(output_root)

    # 加载数据集的npz文件
    npz_file = np.load(os.path.join(input_root, "{}.npz".format(data_flag)))

    # 从npz文件中提取训练、验证和测试数据及标签
    x_train = npz_file['train_images']
    y_train = npz_file['train_labels']
    x_val = npz_file['val_images']
    y_val = npz_file['val_labels']
    x_test = npz_file['test_images']
    y_test = npz_file['test_labels']

    # 如果提供了模型路径，则加载预训练模型
    if model_path is not None:
        # AutoKeras模型保存了完整的架构和权重，可以直接加载
        # PyTorch版本中需要手动加载state_dict
        model = load_model(model_path, custom_objects=ak.CUSTOM_OBJECTS)
        # 使用加载的模型对训练集、验证集和测试集进行评估
        test(model, data_flag, x_train, 'train', output_root, run)
        test(model, data_flag, x_val, 'val', output_root, run)
        test(model, data_flag, x_test, 'test', output_root, run)
        
    # 如果试验次数为0，直接返回，不进行训练（类似于PyTorch版本中num_epochs=0的情况）
    if num_trials == 0:
        return

    # 训练模型
    model = train(data_flag, x_train, y_train, x_val, y_val, task, num_trials, output_root, run)

    # 使用训练好的模型对训练集、验证集和测试集进行评估
    test(model, data_flag, x_train, 'train', output_root, run)
    test(model, data_flag, x_val, 'val', output_root, run)
    test(model, data_flag, x_test, 'test', output_root, run)



def train(data_flag, x_train, y_train, x_val, y_val, task, num_trials, output_root, run):
    """
    训练函数：使用AutoKeras自动构建和训练图像分类模型
    
    Args:
        data_flag: 数据集标识符
        x_train: 训练集图像
        y_train: 训练集标签
        x_val: 验证集图像
        y_val: 验证集标签
        task: 任务类型（如multi-label, binary-class等）
        num_trials: AutoKeras搜索的最大试验次数
        output_root: 输出根目录
        run: 运行标识符
    
    Returns:
        训练好的模型
    """
    
    # 【自动化实现1】：AutoKeras自动创建图像分类器，替代了PyTorch中手动定义的ResNet模型架构
    # 在PyTorch版本中，需要手动选择和定义模型架构：
    # if model_flag == 'resnet18':
    #     model = resnet18(pretrained=False, num_classes=n_classes) if resize else ResNet18(in_channels=n_channels, num_classes=n_classes)
    # elif model_flag == 'resnet50':
    #     model = resnet50(pretrained=False, num_classes=n_classes) if resize else ResNet50(in_channels=n_channels, num_classes=n_classes)
    clf = ak.ImageClassifier(
        multi_label=task=='multi-label, binary-class',  # 根据任务类型设置是否为多标签分类
        project_name=data_flag,  # 项目名称，用于组织不同实验
        # 【自动化实现2】：AutoKeras自动处理GPU分布式训练，PyTorch版本需要手动处理设备分配
        # PyTorch版本中需要：
        # device = torch.device('cuda:{}'.format(gpu_ids[0])) if gpu_ids else torch.device('cpu')
        # model = model.to(device)
        distribution_strategy=tf.distribute.MirroredStrategy(),  # 使用多GPU并行训练策略
        metrics=['AUC', 'accuracy'],  # 评估指标：AUC和准确率
        objective=kerastuner.Objective("val_auc", direction="max"),  # 优化目标：最大化验证AUC
        overwrite=True,  # 覆盖之前的实验结果
        max_trials=num_trials  # 最大试验次数，控制模型搜索的范围
    )

    # 【自动化实现3】：AutoKeras自动处理数据预处理和训练过程
    # PyTorch版本中需要手动创建DataLoader、定义优化器、损失函数和学习率调度器：
    # train_loader = data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    # optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
    # criterion = nn.CrossEntropyLoss() if task != "multi-label, binary-class" else nn.BCEWithLogitsLoss()
    # 
    # 还需要手动实现训练循环：
    # for epoch in trange(num_epochs):
    #     train_loss = train(model, train_loader, task, criterion, optimizer, device, writer)
    #     train_metrics = test(model, train_evaluator, train_loader_at_eval, task, criterion, device, run)
    #     val_metrics = test(model, val_evaluator, val_loader, task, criterion, device, run)
    #     scheduler.step()
    clf.fit(
        x_train,  # 训练集图像
        y_train,  # 训练集标签
        validation_data=(x_val, y_val),  # 验证集数据和标签
        epochs=20  # 训练轮数
    )

    # 【自动化实现4】：AutoKeras自动选择最佳模型架构并导出
    # PyTorch版本中需要手动保存最佳模型：
    # if cur_auc > best_auc:
    #     best_epoch = epoch
    #     best_auc = cur_auc
    #     best_model = deepcopy(model)
    # state = {'net': best_model.state_dict()}
    # torch.save(state, path)
    model = clf.export_model()

    # 尝试将模型保存为TensorFlow SavedModel格式
    try:
        model.save(os.path.join(output_root, '%s_autokeras_%s' % (data_flag, run)), save_format="tf")
    # 如果保存失败，则回退到HDF5格式
    except Exception:
        model.save(os.path.join(output_root, '%s_autokeras_%s.h5' % (data_flag, run)))

    return model

def test(model, data_flag, x, split, output_root, run):
    # 【自动化实现5】：AutoKeras自动处理预测过程，包括模型评估模式设置和激活函数应用
    # PyTorch版本中需要手动设置模型为评估模式并处理输出：
    # model.eval()
    # with torch.no_grad():
    #     for batch_idx, (inputs, targets) in enumerate(data_loader):
    #         outputs = model(inputs.to(device))
    #         if task == 'multi-label, binary-class':
    #             m = nn.Sigmoid()
    #             outputs = m(outputs).to(device)
    #         else:
    #             m = nn.Softmax(dim=1)
    #             outputs = m(outputs).to(device)
    # y_score = y_score.detach().cpu().numpy()
    evaluator = medmnist.Evaluator(data_flag, split)
    y_score = model.predict(x)
    auc, acc = evaluator.evaluate(y_score, output_root, run)
    print('%s  auc: %.5f  acc: %.5f ' % (split, auc, acc))

    return auc, acc


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_flag',
                        default='pathmnist',
                        type=str)
    parser.add_argument('--input_root',
                        default=DEFAULT_ROOT,
                        type=str)
    parser.add_argument('--output_root',
                        default='./autokeras',
                        type=str)
    parser.add_argument('--gpu_ids',
                        default='0',
                        type=str)
    parser.add_argument('--run',
                        default='model1',
                        help='to name a standard evaluation csv file, named as {flag}_{split}_[AUC]{auc:.3f}_[ACC]{acc:.3f}@{run}.csv',
                        type=str)
    parser.add_argument('--model_path',
                        default=None,
                        help='root of the pretrained model to test',
                        type=str)
    parser.add_argument('--num_trials',
                        default=20,
                        help='max_trials of autokeras search space, the script would only test model if num_trials=0',
                        type=int)

    args = parser.parse_args()
    data_flag = args.data_flag
    input_root = args.input_root
    output_root = args.output_root
    gpu_ids = args.gpu_ids
    run = args.run
    model_path = args.model_path
    num_trials = args.num_trials

    main(data_flag, num_trials, input_root, output_root, gpu_ids, run, model_path)
