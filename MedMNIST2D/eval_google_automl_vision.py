import argparse
import os
from glob import glob

import medmnist
import numpy as np
import tensorflow as tf
from medmnist import INFO, Evaluator
from medmnist.info import DEFAULT_ROOT
from PIL import Image
from tqdm import tqdm


def main(data_flag, input_root, output_root, model_dir, run):
    """主函数：评估Google AutoML Vision模型在MedMNIST数据集上的性能
    
    Args:
        data_flag (str): 数据集标识符，如'pathmnist'
        input_root (str): 输入数据根目录
        output_root (str): 输出结果目录
        model_dir (str): 预训练模型目录
        run (str): 运行标识符，用于命名输出文件
    """

    if not os.path.isdir(output_root):
        os.makedirs(output_root)

    # 加载训练集数据（触发下载）
    _ = getattr(medmnist, INFO[data_flag]['python_class'])(
            split="train", root=input_root, download=True)
    
    # 加载预处理的npz文件数据
    dataroot = os.path.join(input_root, '%s.npz' % (data_flag))
    npz_file = np.load(dataroot)

    # 提取各数据集的图像和标签
    train_img = npz_file['train_images']
    train_label = npz_file['train_labels']
    val_img = npz_file['val_images']
    val_label = npz_file['val_labels']
    test_img = npz_file['test_images']
    test_label = npz_file['test_labels']

    # 获取标签字典文件路径和TFLite模型路径
    label_dict_path = glob(os.path.join(model_dir, '*.txt'))[0]
    
    model_path = glob(os.path.join(model_dir, '*.tflite'))[0]
    
    # 解析标签映射文件
    idx = []
    labels = INFO[data_flag]['label']
    task = INFO[data_flag]['task']
    with open(label_dict_path) as f:
        line = f.readline()
        while line:
            idx.append(line[:-1].lower())
            line = f.readline()

    # 构建标签索引映射
    index = []
    for key in labels:
        index.append(idx.index(labels[key].lower()))

    # 对训练集、验证集和测试集进行评估
    test(data_flag, train_img, index, model_path, 'train', output_root, run)
    test(data_flag, val_img, index, model_path, 'val', output_root, run)
    test(data_flag, test_img, index, model_path, 'test', output_root, run)


def load_tflite(ckpt_path):
    """加载TFLite模型并返回模型实例和输入输出详情
    
    Args:
        ckpt_path (str): TFLite模型文件路径
        
    Returns:
        tuple: (模型实例, 输入详情, 输出详情)
    """
    tflite_model = tf.lite.Interpreter(model_path=ckpt_path)
    tflite_model.allocate_tensors()
    input_details = tflite_model.get_input_details()
    output_details = tflite_model.get_output_details()

    return tflite_model, input_details, output_details


def test_single_img(img, tflite_model, input_details, output_details):
    """对单张图像进行预测
    
    Args:
        img: 输入图像数组
        tflite_model: TFLite模型实例
        input_details: 模型输入详情
        output_details: 模型输出详情
        
    Returns:
        numpy.ndarray: 预测分数数组
    """
    # 图像预处理：调整大小为224x224，转换为RGB格式
    img = Image.fromarray(np.uint8(img)).resize((224, 224)).convert('RGB')
    img = np.expand_dims(np.array(img), axis=0)
    
    # 使用TFLite模型进行推理
    tflite_model.set_tensor(input_details[0]['index'], img)
    tflite_model.invoke()
    score = tflite_model.get_tensor(output_details[0]['index'])
    score = np.array(score).squeeze().astype(np.float32) / 255
    return score


def get_key(dic, val):
    """根据值查找字典中的键
    
    Args:
        dic (dict): 目标字典
        val: 要查找的值
        
    Returns:
        对应的键，如果未找到则返回None
    """
    for key in dic:
        if dic[key] == val:
            return key


def test(data_flag, images, index, model_path, split, output_root, run):
    """评估模型在指定数据集上的性能
    
    Args:
        data_flag (str): 数据集标识符
        images (numpy.ndarray): 图像数据数组
        index (list): 标签索引映射
        model_path (str): 模型文件路径
        split (str): 数据集分割类型（train/val/test）
        output_root (str): 输出目录
        run (str): 运行标识符
        
    Returns:
        tuple: (AUC值, 准确率)
    """
    # 初始化评估器
    evaluator = medmnist.Evaluator(data_flag, split)

    # 加载TFLite模型
    tflite_model, input_details, output_details = load_tflite(model_path)

    # 初始化预测分数数组
    y_score = np.zeros((images.shape[0], len(index)))

    # 对每张图像进行预测
    for idx in tqdm(range(images.shape[0])):
        img = images[idx]    
        score = test_single_img(img, tflite_model, input_details, output_details)[index]        
        score = np.expand_dims(score, axis=0)
        y_score[idx] = score

    # 计算并输出评估指标
    auc, acc = evaluator.evaluate(y_score, output_root, run)
    print('%s  auc: %.5f  acc: %.5f' % (split, auc, acc))

    return auc, acc


if __name__ == '__main__':
    # 命令行参数解析
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_flag',
                        default='pathmnist',
                        type=str)
    parser.add_argument('--input_root',
                        default=DEFAULT_ROOT,
                        type=str)
    parser.add_argument('--output_root',
                        default='./automl_vision',
                        type=str)
    parser.add_argument('--model_path',
                        default='./MedMNIST_models/pathmnist/automl_vision_1',
                        help='root of the pretrained model to test',
                        type=str)
    parser.add_argument('--run',
                        default='model1',
                        help='to name a standard evaluation csv file, named as {flag}_{split}_[AUC]{auc:.3f}_[ACC]{acc:.3f}@{run}.csv',
                        type=str)

    args = parser.parse_args()
    # 解析命令行参数
    data_flag = args.data_flag
    input_root = args.input_root
    model_path = args.model_path
    output_root = args.output_root
    run = args.run

    # 执行主函数
    main(data_flag, input_root, output_root, model_path, run)
