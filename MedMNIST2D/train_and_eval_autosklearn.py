import argparse
import os

import autosklearn.classification
import joblib
import medmnist
import numpy as np
from medmnist import INFO, Evaluator
from medmnist.info import DEFAULT_ROOT


def main(data_flag, time, input_root, output_root, run, model_path):
    
    # AutoSklearn版本中不需要设置学习率和学习率调度器，因为AutoSklearn会自动优化这些超参数
    # PyTorch版本中需要手动设置：
    # lr = 0.001
    # gamma=0.1
    # milestones = [0.5 * num_epochs, 0.75 * num_epochs]
    
    time = time * 60 * 60  # 将小时转换为秒
    
    info = INFO[data_flag]
    task = info['task']
    
    # 不需要手动设置通道和标签类别数，AutoSklearn会自动处理这些信息
    # PyTorch版本中需要：
    # n_channels = 3 if as_rgb else info['n_channels']
    # n_classes = len(info['label'])
    
    _ = getattr(medmnist, INFO[data_flag]['python_class'])(
            split="train", root=input_root, download=True)
    
    # 不需要设置GPU设备，AutoSklearn会自动处理计算资源分配
    # PyTorch版本中需要：
    # device = torch.device('cuda:{}'.format(gpu_ids[0])) if gpu_ids else torch.device('cpu')
    # model = model.to(device)
    
    output_root = os.path.join(output_root, data_flag)
    if not os.path.isdir(output_root):
        os.makedirs(output_root)
    # 直接加载预处理好的npz文件，而不是手动创建DataLoader
    # PyTorch版本中需要手动创建数据集和数据加载器，并设置batch_size、shuffle等参数
    npz_file = np.load(os.path.join(input_root, "{}.npz".format(data_flag)))
    x_train = npz_file['train_images']
    y_train = npz_file['train_labels']
    x_val = npz_file['val_images']
    y_val = npz_file['val_labels']
    x_test = npz_file['test_images']
    y_test = npz_file['test_labels']
    # 将图像数据重塑为二维数组，AutoSklearn可以直接处理这种格式
    # PyTorch版本中需要保持原始形状并使用DataLoader批量处理
    size = x_train[0].size
    X_train = x_train.reshape(x_train.shape[0], size, )
    X_val = x_val.reshape(x_val.shape[0], size, )
    X_test = x_test.reshape(x_test.shape[0], size, )
    
    # 根据任务类型处理标签
    if task != 'multi-label, binary-class':
        y_train = y_train.ravel()
        y_val = y_val.ravel()
        y_test = y_test.ravel()
    # 如果有预训练模型，则加载并评估
    if model_path is not None:
        model = joblib.load(model_path)
        test(model, data_flag, X_train, 'train', output_root, run)
        test(model, data_flag, X_val, 'val', output_root, run)
        test(model, data_flag, X_test, 'test', output_root, run)
    # 如果时间为0，只进行模型评估，不训练
    if time == 0:
        return
    # AutoSklearn自动模型训练
    model = train(data_flag, time, X_train, y_train, X_val, y_val, run)
    
    # 评估模型
    test(model, data_flag, X_train, 'train', output_root, run)
    test(model, data_flag, X_val, 'val', output_root, run)
    test(model, data_flag, X_test, 'test', output_root, run)

def train(data_flag, time, X_train, y_train, X_val, y_val, run):
    # AutoSklearn的核心：自动化的机器学习模型训练
    # 不需要手动选择模型架构（如ResNet18/50），AutoSklearn会自动尝试多种模型
    # 不需要手动设置损失函数、优化器和学习率调度器，AutoSklearn会自动优化这些参数
    automl = autosklearn.classification.AutoSklearnClassifier(
        time_left_for_this_task=int(time),  # 总时间限制
        per_run_time_limit=int(time/10),     # 单个模型运行时间限制
        tmp_folder='./tmp/autosklearn_classification_medmnist_tmp/%s' % (data_flag),
        output_folder='./tmp/autosklearn_classification_medmnist_out/%s' % (data_flag),
        ml_memory_limit=9216,                # 内存限制
        ensemble_memory_limit=6144,          # 集成模型内存限制
        n_jobs=4,                            # 并行作业数
    )
    # AutoSklearn会自动处理数据预处理、特征工程、模型选择和超参数优化
    # PyTorch版本中需要手动设置数据预处理、定义模型架构、损失函数和优化器
    automl.fit(X_train, y_train, X_val, y_val)
    # 保存模型
    joblib.dump(automl, os.path.join(output_root, '%s_autosklearn_%s.m' % (data_flag, run)))
    return automl



def test(model, data_flag, x, split, output_root, run):
    # 评估函数，与PyTorch版本类似，但更简单，因为AutoSklearn封装了预测逻辑
    evaluator = medmnist.Evaluator(data_flag, split)
    # 直接使用predict_proba方法获取预测概率
    # PyTorch版本中需要手动设置模型为评估模式、处理输出和应用激活函数
    y_score = model.predict_proba(x)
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
                        default='./autosklearn',
                        type=str)
    parser.add_argument('--time',
                        default=2,
                        help='run time (hours) for autokeras, the script will only test models if set time to 0',
                        type=int)
    parser.add_argument('--run',
                        default='model1',
                        help='to name a standard evaluation csv file, named as {flag}_{split}_[AUC]{auc:.3f}_[ACC]{acc:.3f}@{run}.csv',
                        type=str)
    parser.add_argument('--model_path',
                        default=None,
                        help='root of the pretrained model to test',
                        type=str)

    args = parser.parse_args()
    data_flag = args.data_flag
    input_root = args.input_root
    output_root = args.output_root
    time = args.time
    run = args.run
    model_path = args.model_path

    main(data_flag, time, input_root, output_root, run, model_path)
    