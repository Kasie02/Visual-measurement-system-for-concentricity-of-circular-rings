"""
工具函数模块，实现各项核心算法
"""
import cv2
import numpy as np
from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def read_and_validate_image(image_path: str) -> np.ndarray:
    """
    模块1: 图像读取与输入校验
    Args:
        image_path: 图像文件路径
    Returns:
        BGR格式的图像数组
    Raises:
        FileNotFoundError: 文件不存在或无法读取
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像文件: {image_path}")
    return img


def preprocess_image(image: np.ndarray, config: Dict) -> np.ndarray:
    """
    模块2: 图像预处理 (对应噪声抑制技术)
    Args:
        image: 原始BGR图像
        config: 预处理配置参数
    Returns:
        预处理后的图像
    """
    # 中值滤波去噪
    denoised = cv2.medianBlur(image, config['median_blur_kernel'])

    # 可选形态学平滑
    if config.get('morphology', False):
        kernel = np.ones((config['morph_kernel'], config['morph_kernel']), np.uint8)
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)

    return denoised


def multi_color_segmentation(image: np.ndarray, color_config: Dict) -> Dict[str, np.ndarray]:
    """
    模块3: 多颜色通道分割 (核心创新点)
    通过HSV颜色空间和动态阈值，提取三个圆环的颜色区域
    Args:
        image: BGR图像
        color_config: 颜色阈值配置，包含emitter, reference, extractor的HSV范围
    Returns:
        三个圆环的二值掩码字典
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = {}

    for name, thresholds in color_config.items():
        lower = np.array(thresholds['lower'], dtype=np.uint8)
        upper = np.array(thresholds['upper'], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        # 形态学后处理：去除小噪点，闭合内部空洞
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        masks[name] = mask

    return masks


def extract_contour_points(masks: Dict[str, np.ndarray], filter_config: Dict) -> Dict[str, np.ndarray]:
    """
    模块4: 边缘提取与轮廓筛选
    从二值掩码中提取边缘点集，并通过面积和圆形度筛选有效轮廓
    Args:
        masks: 三个圆环的二值掩码
        filter_config: 轮廓筛选配置 (面积范围)
    Returns:
        三个圆环的边缘点集 (Nx2数组，坐标格式为(x, y))
    """
    contours_points = {}

    for name, mask in masks.items():
        # 查找所有轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not contours:
            print(f"警告: 未在{name}掩码中找到轮廓")
            contours_points[name] = np.empty((0, 2))
            continue

        # 筛选面积大于阈值的轮廓
        min_area = filter_config.get('min_area', 500)
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
        if not valid_contours:
            valid_contours = contours  # 如果没有符合面积条件的，则全部使用

        # 选择面积最大的轮廓
        largest_contour = max(valid_contours, key=cv2.contourArea)

        # 提取边缘点集
        points = largest_contour.squeeze()
        if len(points.shape) == 1:
            points = points.reshape(1, 2)
        contours_points[name] = points

    return contours_points


def least_squares_circle_fit(points: np.ndarray) -> Tuple[Tuple[float, float], float]:
    """
    模块5: 最小二乘法圆拟合
    拟合圆心坐标和半径
    Args:
        points: 边缘点集，形状(N, 2)，每行是(x, y)坐标
    Returns:
        圆心坐标 (x0, y0), 半径 r
    """
    if points.shape[0] < 3:
        print("警告: 点集数量不足，无法进行圆拟合")
        return (0.0, 0.0), 0.0

    x = points[:, 0]
    y = points[:, 1]
    A = np.vstack([2 * x, 2 * y, np.ones_like(x)]).T
    b = x ** 2 + y ** 2

    try:
        c = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        print("警告: 最小二乘求解失败")
        return (0.0, 0.0), 0.0

    x0 = c[0]
    y0 = c[1]
    r = np.sqrt(c[0] ** 2 + c[1] ** 2 + c[2])

    return (x0, y0), r


def calculate_coaxiality(circles: Dict, eval_config: Dict) -> Dict[str, Any]:
    """
    模块6: 同轴度计算与分级评估
    以内提取极为基准，计算发射极和外提取极的同轴度
    Args:
        circles: 包含三个圆拟合结果的字典
        eval_config: 评估配置
    Returns:
        包含圆心距、同轴度、分级结果的字典
    """
    # 获取基准圆参数（内提取极）
    ref_center = circles['reference']['center']
    ref_radius = circles['reference']['radius']

    result = {
        'distance_emitter': -1.0,
        'distance_extractor': -1.0,
        'coaxiality_emitter': -1.0,
        'coaxiality_extractor': -1.0,
        'avg_coaxiality': -1.0,
        'grade': '未知'
    }

    # 计算发射极
    if 'emitter' in circles:
        emit_center = circles['emitter']['center']
        emit_radius = circles['emitter']['radius']
        delta_d = np.linalg.norm(np.array(emit_center) - np.array(ref_center))
        coaxiality = (delta_d / max(emit_radius, ref_radius)) * 100.0
        result['distance_emitter'] = delta_d
        result['coaxiality_emitter'] = coaxiality

    # 计算外提取极
    if 'extractor' in circles:
        extr_center = circles['extractor']['center']
        extr_radius = circles['extractor']['radius']
        delta_d = np.linalg.norm(np.array(extr_center) - np.array(ref_center))
        coaxiality = (delta_d / max(extr_radius, ref_radius)) * 100.0
        result['distance_extractor'] = delta_d
        result['coaxiality_extractor'] = coaxiality

    # 计算平均同轴度
    valid_values = []
    if result['coaxiality_emitter'] >= 0:
        valid_values.append(result['coaxiality_emitter'])
    if result['coaxiality_extractor'] >= 0:
        valid_values.append(result['coaxiality_extractor'])
    if valid_values:
        result['avg_coaxiality'] = sum(valid_values) / len(valid_values)

    # 四级分级评估
    avg_c = result['avg_coaxiality']
    if avg_c < eval_config['excellent_thresh']:
        result['grade'] = eval_config['excellent_grade']
    elif avg_c < eval_config['good_thresh']:
        result['grade'] = eval_config['good_grade']
    elif avg_c < eval_config['fair_thresh']:
        result['grade'] = eval_config['fair_grade']
    else:
        result['grade'] = eval_config['poor_grade']

    return result


def visualize_results(original_image: np.ndarray, results: Dict, output_config: Dict) -> str:
    """
    模块7: 结果可视化与报告输出
    Args:
        original_image: 原始BGR图像
        results: 包含所有计算结果的字典
        output_config: 输出配置
    Returns:
        保存的结果图片路径
    """
    img_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    circles = results['circles']

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('圆环同轴度测量系统 - 多维评估界面', fontsize=16)

    # 子图1: 原图与圆心标注
    ax1 = axes[0, 0]
    ax1.imshow(img_rgb)
    ax1.set_title('1. 原始图像与圆心定位')
    colors = {'emitter': 'red', 'reference': 'yellow', 'extractor': 'blue'}
    for name, circ in circles.items():
        center = circ['center']
        ax1.plot(center[0], center[1], 'o', color=colors[name], markersize=8, label=name)
    ax1.legend()
    ax1.axis('off')

    # 子图2: 拟合圆与圆心连线
    ax2 = axes[0, 1]
    ax2.imshow(img_rgb)
    ax2.set_title('2. 拟合圆环与圆心偏移')
    ref_center = circles['reference']['center']
    for name, circ in circles.items():
        center, radius = circ['center'], circ['radius']
        circle = plt.Circle(center, radius, fill=False, edgecolor=colors[name], linewidth=2)
        ax2.add_patch(circle)
        if name != 'reference':
            ax2.plot([ref_center[0], center[0]], [ref_center[1], center[1]], 'g--', linewidth=1)
    ax2.axis('off')

    # 子图3: 偏差映射（不重合区域）
    ax3 = axes[1, 0]
    ax3.imshow(img_rgb)
    ax3.set_title('3. 偏差映射 (与基准圆的不重合区域)')
    ref_circ = circles['reference']
    y, x = np.ogrid[:original_image.shape[0], :original_image.shape[1]]
    ref_mask = (x - ref_circ['center'][0]) ** 2 + (y - ref_circ['center'][1]) ** 2 <= ref_circ['radius'] ** 2
    for name, circ in circles.items():
        if name == 'reference':
            continue
        target_mask = (x - circ['center'][0]) ** 2 + (y - circ['center'][1]) ** 2 <= circ['radius'] ** 2
        diff_mask = np.logical_xor(target_mask, ref_mask)
        overlay = np.zeros((*original_image.shape[:2], 4))
        if name == 'emitter':
            overlay[diff_mask] = [1, 0, 0, 0.3]   # 红色半透明
        else:
            overlay[diff_mask] = [0, 0, 1, 0.3]   # 蓝色半透明
        ax3.imshow(overlay)
    ax3.axis('off')

    # 子图4: 测量结果与评估决策
    ax4 = axes[1, 1]
    ax4.axis('off')
    ax4.set_title('4. 测量结果与评估决策')
    text_str = f"""
    基准圆 (内提取极):
      圆心: ({circles['reference']['center'][0]:.1f}, {circles['reference']['center'][1]:.1f})
      半径: {circles['reference']['radius']:.1f} 像素

    发射极 (红色):
      圆心距 Δd: {results['distance_emitter']:.2f} 像素
      同轴度 η: {results['coaxiality_emitter']:.2f}%

    外提取极 (蓝色):
      圆心距 Δd: {results['distance_extractor']:.2f} 像素
      同轴度 η: {results['coaxiality_extractor']:.2f}%

    {'='*25}
    平均同轴度: {results['avg_coaxiality']:.2f}%
    评估等级: {results['grade']}
    """
    ax4.text(0.1, 0.5, text_str, transform=ax4.transAxes, fontsize=12,
             verticalalignment='center', fontdict={'family': 'SimHei'})

    plt.tight_layout()

    # 保存结果图片
    import os
    save_dir = output_config['save_path']
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    output_path = os.path.join(save_dir, 'measurement_result.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.show()

    return output_path