#!/usr/bin/env python3
"""
基于成功的LoRA方法训练Qwen3
避免直接修改模型权重，使用PEFT LoRA适配器
"""

import os
import json
import torch
import logging
from typing import Dict, List
from tqdm import tqdm
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM
)
from peft import (
    LoraConfig, 
    get_peft_model, 
    TaskType,
    PeftModel
)
# from datasets import Dataset  # 不需要，使用手动数据处理
import requests

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_gpt4_data(data_path: str):
    """下载GPT-4训练数据"""
    if os.path.exists(data_path):
        logger.info(f"数据文件已存在: {data_path}")
        return
    
    url = "https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM/main/data/alpaca_gpt4_data.json"
    
    try:
        logger.info("正在下载GPT-4训练数据...")
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        with open(data_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        
        logger.info(f"数据下载完成: {data_path}")
    except Exception as e:
        logger.error(f"下载失败: {e}")
        raise

def format_instruction_qwen3(sample: Dict) -> str:
    """将Alpaca格式转换为Qwen3对话格式"""
    instruction = sample['instruction']
    input_text = sample.get('input', '')
    output = sample['output']
    
    # Qwen3使用ChatML格式
    if input_text:
        text = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{instruction}\n{input_text}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
    else:
        text = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
    
    return text

class Qwen3LoRATrainer:
    def __init__(self, model_path: str, train_data: List[Dict], output_dir: str):
        self.model_path = model_path
        self.train_data = train_data
        self.output_dir = output_dir
        
        # 加载tokenizer
        logger.info("正在加载tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side='right'
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载基础模型 - 使用与成功脚本相同的配置
        logger.info("正在加载基础模型...")
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,  # 使用与成功脚本相同的数据类型
            device_map='auto',
            trust_remote_code=True
        )
        
        # LoRA配置 - 使用与成功脚本相同的配置
        self.lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,  # rank
            lora_alpha=32,  # alpha
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            inference_mode=False
        )
        
        logger.info("正在应用LoRA适配器...")
        # 使用PEFT应用LoRA - 与成功脚本完全相同的方法
        self.model = get_peft_model(self.base_model, self.lora_config)
        
        # 打印可训练参数信息
        trainable_params = 0
        all_param = 0
        for _, param in self.model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        
        logger.info(f"🎯 可训练参数: {trainable_params:,} / 总参数: {all_param:,}")
        logger.info(f"📊 可训练比例: {100 * trainable_params / all_param:.2f}%")
    
    def prepare_training_data(self):
        """准备训练数据"""
        logger.info("正在准备训练数据...")
        
        # 格式化训练文本
        formatted_data = []
        for sample in self.train_data:
            text = format_instruction_qwen3(sample)
            formatted_data.append(text)
        
        return formatted_data
    
    def train(self):
        """开始训练 - 手动训练循环，避免Trainer依赖"""
        logger.info("🚀 开始LoRA训练...")
        
        # 准备训练数据
        train_texts = self.prepare_training_data()
        
        # 训练参数
        learning_rate = 1e-4
        num_epochs = 1
        batch_size = 1
        gradient_accumulation_steps = 8
        max_length = 512
        
        # 设置优化器
        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=learning_rate
        )
        
        # 设置模型为训练模式
        self.model.train()
        
        total_steps = len(train_texts) // (batch_size * gradient_accumulation_steps)
        logger.info(f"总训练步数: {total_steps}")
        
        # 训练循环
        for epoch in range(num_epochs):
            logger.info(f"开始第 {epoch+1}/{num_epochs} 个epoch")
            
            epoch_loss = 0
            step = 0
            
            # 创建进度条
            pbar = tqdm(range(0, len(train_texts), batch_size), desc=f"Epoch {epoch+1}")
            
            for i in pbar:
                batch_texts = train_texts[i:i+batch_size]
                
                # Tokenize批次
                inputs = self.tokenizer(
                    batch_texts,
                    truncation=True,
                    padding=True,
                    max_length=max_length,
                    return_tensors="pt"
                )
                
                # 移动到设备
                if torch.cuda.is_available():
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                
                # 设置labels（用于计算loss）
                labels = inputs["input_ids"].clone()
                
                # 前向传播
                outputs = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    labels=labels
                )
                
                loss = outputs.loss / gradient_accumulation_steps
                
                # 反向传播
                loss.backward()
                
                epoch_loss += loss.item()
                
                # 梯度累积
                if (step + 1) % gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                
                step += 1
                
                # 更新进度条
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
                
                # 限制训练样本数量（避免过度训练）
                if step >= total_steps:
                    break
            
            avg_loss = epoch_loss / step if step > 0 else 0
            logger.info(f"Epoch {epoch+1} 平均损失: {avg_loss:.4f}")
        
        # 保存LoRA适配器
        logger.info(f"💾 保存LoRA适配器到: {self.output_dir}")
        os.makedirs(self.output_dir, exist_ok=True)
        self.model.save_pretrained(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        
        logger.info("🎉 LoRA训练完成！")

def main():
    # 配置
    model_path = "/home/eddy/model_storage/Qwen3-1.7B"
    data_path = "./data/alpaca_gpt4_data.json"
    output_dir = "./output/qwen3-gpt4-lora"  # LoRA适配器输出目录
    max_samples = 500  # 适中的样本数量
    
    # 检查模型路径
    if not os.path.exists(model_path):
        logger.error(f"❌ 模型路径不存在: {model_path}")
        logger.error("请先运行下载脚本: bash /home/eddy/model_storage/download_model_bash.sh")
        return
    
    # 下载训练数据
    download_gpt4_data(data_path)
    
    # 加载和预处理数据
    logger.info("正在加载和预处理数据...")
    with open(data_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    # 限制样本数量
    train_data = raw_data[:max_samples]
    logger.info(f"加载了 {len(train_data)} 个训练样本")
    
    try:
        # 创建训练器
        trainer = Qwen3LoRATrainer(model_path, train_data, output_dir)
        
        # 开始训练
        trainer.train()
        
        logger.info("✅ 训练完成！")
        logger.info(f"LoRA适配器保存在: {output_dir}")
        logger.info("现在可以使用以下命令测试模型：")
        logger.info("python src/chat_with_qwen3_lora.py")
        
    except Exception as e:
        logger.error(f"❌ 训练过程中出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
