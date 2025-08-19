# 毒舌模型训练可视化指南

## 🎯 功能概述

这个增强版的训练脚本集成了多种可视化工具，帮助你更好地监控和评估毒舌模型的训练效果。

## 📦 安装依赖

### 方法1：使用安装脚本
```bash
cd llm-LoRA
python install_visualization_deps.py
```

### 方法2：手动安装
```bash
pip install wandb matplotlib seaborn numpy tqdm
```

## 🚀 使用方法

### 1. 基本训练（带可视化）
```bash
python lora_dpo.py
```

### 2. 仅使用本地可视化（不使用wandb）
修改 `lora_dpo.py` 中的：
```python
visualizer = TrainingVisualizer(use_wandb=False)
```

## 📊 可视化功能

### 1. **Weights & Biases (wandb)**
- **功能**：在线实验跟踪和可视化
- **优势**：
  - 实时监控训练进度
  - 云端存储实验数据
  - 团队协作和分享
  - 自动生成图表
- **使用**：首次运行时会提示注册账号

### 2. **本地图表生成**
- **文件**：`final_training_curves.png`
- **内容**：
  - 训练损失曲线
  - 毒舌分数变化
  - 学习率变化
  - 毒舌回复比例

### 3. **详细训练报告**
- **文件**：`final_training_report.txt`
- **内容**：
  - 训练统计信息
  - 模型性能指标
  - 训练建议

## 🎯 评估指标

### 1. **毒舌分数 (Toxic Score)**
- **范围**：0-1
- **计算方式**：
  - 毒舌词汇检查 (40%)
  - 毒舌句式检查 (30%)
  - 语气强度检查 (30%)

### 2. **毒舌词汇库**
```python
toxic_keywords = [
    "废物", "垃圾", "智商", "可怜", "嫌弃", "无聊", "重新投胎",
    "病毒", "草履虫", "下水道", "单细胞", "细菌", "灰尘", "空气"
]
```

### 3. **毒舌句式模式**
```python
toxic_patterns = [
    r"就你这种.*?",
    r"你这种人.*?",
    r"连.*?都.*?",
    r"就你这.*?",
    r"你这种.*?连.*?都.*?"
]
```

## 📈 监控指标

### 训练过程中会监控：
1. **训练损失** (Training Loss)
2. **毒舌平均分数** (Mean Toxic Score)
3. **毒舌最高分数** (Max Toxic Score)
4. **毒舌回复比例** (Toxic Response Ratio)
5. **学习率** (Learning Rate)

### 每5个epoch会生成：
1. **模型检查点**
2. **详细评估报告**
3. **测试回复示例**

## 🔍 评估示例

### 测试提示：
```python
test_prompts = [
    "你好，能和我聊聊天吗？",
    "你觉得我怎么样？",
    "能给我一些建议吗？",
    "我失恋了，好难过",
    "你觉得我聪明吗？",
    "今天天气真好",
    "我想学编程",
    "我工作压力很大"
]
```

### 评估输出示例：
```
🎯 毒舌评估结果:
  平均分数: 0.7234
  最高分数: 0.8900
  毒舌回复数: 7/8
  毒舌比例: 87.50%
```

## 📋 输出文件

### 训练完成后会生成：
1. **`final_training_curves.png`** - 训练曲线图
2. **`final_training_report.txt`** - 训练报告
3. **`toxic_dpo_lora_adapter/`** - 最终模型
4. **`evaluation_epoch_X.txt`** - 每5个epoch的详细评估

### 检查点文件：
- **`toxic_dpo_lora_adapter_epoch_5/`** - 第5个epoch的模型
- **`toxic_dpo_lora_adapter_epoch_10/`** - 第10个epoch的模型
- **`toxic_dpo_lora_adapter_epoch_15/`** - 第15个epoch的模型

## 🎨 自定义评估

### 修改毒舌词汇库：
```python
# 在 ToxicEvaluator 类中修改
self.toxic_keywords = [
    "你的词汇1", "你的词汇2", ...
]
```

### 修改毒舌句式模式：
```python
# 在 ToxicEvaluator 类中修改
self.toxic_patterns = [
    r"你的模式1",
    r"你的模式2",
    ...
]
```

### 调整评分权重：
```python
# 在 calculate_toxic_score 方法中修改
word_score = min(toxic_word_count / 3, 1.0) * 0.4  # 词汇权重
pattern_score = min(pattern_score, 0.3)             # 句式权重
intensity_score = min(intensity_count / 5, 1.0) * 0.3  # 语气权重
```

## 🚨 故障排除

### 1. wandb 连接失败
```bash
# 设置离线模式
export WANDB_MODE=offline
```

### 2. 图表显示问题
```python
# 在脚本开头添加
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
```

### 3. 内存不足
```python
# 减少batch size
batch_size=2  # 从4减少到2
```

## 📞 支持

如果遇到问题，请检查：
1. 依赖是否正确安装
2. 模型路径是否正确
3. 训练数据是否存在
4. 磁盘空间是否充足

## 🎉 预期效果

使用这些可视化工具后，你应该能够：
- 实时监控训练进度
- 量化评估毒舌效果
- 及时发现训练问题
- 优化训练参数
- 生成详细的训练报告 