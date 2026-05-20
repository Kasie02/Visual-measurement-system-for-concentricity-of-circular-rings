"""
基于圆环形离子液体电喷雾推力器装配需要的圆环同轴度测量方法
专利算法核心实现 - 支持手动选择图片
"""

import tkinter as tk
from tkinter import filedialog
from typing import Dict, Any

import config
from utils import (
    read_and_validate_image,
    preprocess_image,
    multi_color_segmentation,
    extract_contour_points,
    least_squares_circle_fit,
    calculate_coaxiality,
    visualize_results
)


class CoaxialityMeasurer:

    def __init__(self, config: Dict[str, Any]):
        """
        初始化测量器
        Args:
            config: 配置文件中的参数字典
        """
        self.config = config
        self.results = {}  # 存储中间和最终结果

    def run(self, image_path: str) -> Dict[str, Any]:
        """
        运行完整测量流程（模块1-7）
        Args:
            image_path: 输入图像路径
        Returns:
            包含所有测量结果的字典
        """
        print(f"开始处理图像: {image_path}")

        # --- 模块1: 图像读取与输入校验 ---
        print("模块1：读取图像...")
        image = read_and_validate_image(image_path)
        self.results['original_image'] = image

        # --- 模块2: 图像预处理 ---
        print("模块2：图像预处理...")
        preprocessed_img = preprocess_image(image, self.config['preprocess'])
        self.results['preprocessed_image'] = preprocessed_img

        # --- 模块3: 多颜色通道分割 ---
        print("模块3：多颜色通道分割...")
        masks = multi_color_segmentation(preprocessed_img, self.config['color_thresholds'])
        self.results['masks'] = masks

        # --- 模块4: 边缘提取与轮廓筛选 ---
        print("模块4：提取边缘点集...")
        contours_points = extract_contour_points(masks, self.config['contour_filter'])
        self.results['contours_points'] = contours_points

        # --- 模块5: 最小二乘圆拟合 ---
        print("模块5：最小二乘圆拟合...")
        circles = {}
        for name, points in contours_points.items():
            center, radius = least_squares_circle_fit(points)
            circles[name] = {'center': center, 'radius': radius}
            print(f"  {name}: 圆心=({center[0]:.2f}, {center[1]:.2f}), 半径={radius:.2f}")
        self.results['circles'] = circles

        # --- 模块6: 同轴度计算与分级评估 ---
        print("模块6：计算同轴度与分级评估...")
        evaluation = calculate_coaxiality(circles, self.config['evaluation'])
        self.results.update(evaluation)

        # --- 模块7: 结果可视化与报告输出 ---
        print("模块7：生成可视化结果...")
        output_path = visualize_results(image, self.results, self.config['output'])
        self.results['output_path'] = output_path
        print(f"结果图片已保存至: {output_path}")

        self._print_summary(evaluation)
        return self.results

    def _print_summary(self, evaluation: Dict):
        """打印最终评估报告"""
        print("\n" + "=" * 40)
        print("最终测量报告")
        print("=" * 40)
        print(f"发射极与基准圆圆心距: {evaluation['distance_emitter']:.2f} 像素")
        print(f"发射极同轴度: {evaluation['coaxiality_emitter']:.2f}%")
        print(f"外提取极与基准圆圆心距: {evaluation['distance_extractor']:.2f} 像素")
        print(f"外提取极同轴度: {evaluation['coaxiality_extractor']:.2f}%")
        print(f"平均同轴度: {evaluation['avg_coaxiality']:.2f}%")
        print(f"最终评估结果: {evaluation['grade']}")


if __name__ == '__main__':
    # 用户选择图片
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="请选择圆环同轴度测量图片",
        filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
    )

    if not file_path:
        print("未选择任何图片，程序退出。")
        exit()

    print(f"用户选择的图片: {file_path}")

    # 初始化测量器并运行
    measurer = CoaxialityMeasurer(config.CONFIG)
    results = measurer.run(file_path)