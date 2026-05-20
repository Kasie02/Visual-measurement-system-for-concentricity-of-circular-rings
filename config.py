"""
配置文件：集中管理所有算法参数
"""

# 图像预处理配置
PREPROCESS_CONFIG = {
    'median_blur_kernel': 5,   # 中值滤波核大小
    'morphology': True,        # 是否进行形态学操作
    'morph_kernel': 3,         # 形态学核大小
}

# 颜色阈值配置 (HSV空间)
# 注意：这些阈值需要根据实际标记颜色进行微调
COLOR_THRESHOLDS = {
    'emitter': {      # 发射极 - 红色
        'lower': [0, 100, 100],
        'upper': [10, 255, 255]
    },
    'reference': {    # 内提取极 (基准圆) - 黄色
        'lower': [20, 100, 100],
        'upper': [30, 255, 255]
    },
    'extractor': {    # 外提取极 - 黑色/深色
        'lower': [0, 0, 0],
        'upper': [180, 255, 50]
    }
}

# 轮廓筛选配置
CONTOUR_FILTER_CONFIG = {
    'min_area': 500,           # 最小轮廓面积 (像素^2)
}

# 评估标准配置 (与专利完全一致)
EVALUATION_CONFIG = {
    'excellent_thresh': 5.0,   # η < 5%
    'excellent_grade': '同轴度极佳',
    'good_thresh': 10.0,       # 5% ≤ η < 10%
    'good_grade': '同轴度良好',
    'fair_thresh': 20.0,       # 10% ≤ η < 20%
    'fair_grade': '同轴度一般',
    'poor_grade': '同轴度较差', # η ≥ 20%
}

# 输出配置
OUTPUT_CONFIG = {
    'save_path': './results',
}

# 汇总所有配置
CONFIG = {
    'preprocess': PREPROCESS_CONFIG,
    'color_thresholds': COLOR_THRESHOLDS,
    'contour_filter': CONTOUR_FILTER_CONFIG,
    'evaluation': EVALUATION_CONFIG,
    'output': OUTPUT_CONFIG,
}