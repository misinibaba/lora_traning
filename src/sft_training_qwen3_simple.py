#!/usr/bin/env python3
"""
使用GPT-4数据对Qwen3-1.7B进行LoRA SFT训练
简化版本：不依赖BitsAndBytes，避免兼容性问题
"""
import os
import json
import torch
import logging
from dataclasses import dataclass
from typing import Optional, Dict, List
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import requests
from tqdm import tqdm

# 手动导入LoRA相关功能，避开BitsAndBytes依赖
try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ PEFT导入失败: {e}")
    print("🔄 尝试不使用PEFT进行训练...")
    PEFT_AVAILABLE = False

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_gpt4_data(data_path: str):
    """下载GPT-4生成的Alpaca数据"""
    if os.path.exists(data_path):
        logger.info(f"数据文件已存在: {data_path}")
        return
    
    logger.info("正在下载GPT-4 Alpaca数据...")
    url = "https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM/main/data/alpaca_gpt4_data.json"
    
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        with open(data_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        
        logger.info(f"数据下载完成: {data_path}")
    except Exception as e:
        logger.error(f"下载失败: {e}")
        raise

def format_instruction_qwen3(sample: Dict) -> Dict:
    """将Alpaca格式转换为Qwen3对话格式"""
    instruction = sample['instruction']
    input_text = sample.get('input', '')
    output = sample['output']
    
    # Qwen3使用类似ChatML的格式
    if input_text:
        prompt = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{instruction}\n{input_text}<|im_end|>\n<|im_start|>assistant\n"
    else:
        prompt = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
    
    return {
        'prompt': prompt,
        'response': output + "<|im_end|>"
    }

class SimpleQwen3Trainer:
    def __init__(self, model, tokenizer, train_data, output_dir, use_lora=True):
        self.model = model
        self.tokenizer = tokenizer
        self.train_data = train_data
        self.output_dir = output_dir
        self.use_lora = use_lora and PEFT_AVAILABLE
        
        # 训练参数
        self.learning_rate = 2e-4 if self.use_lora else 5e-5  # LoRA可以用更高学习率
        self.batch_size = 1
        self.gradient_accumulation_steps = 4
        self.max_length = 512
        
        # 只训练需要梯度的参数
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=0.01
        )
        
        # 学习率调度器
        total_steps = len(train_data) // self.gradient_accumulation_steps
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps
        )
    
    def prepare_batch(self, batch_data):
        """准备训练批次"""
        prompts = []
        responses = []
        
        for item in batch_data:
            prompts.append(item['prompt'])
            responses.append(item['response'])
        
        # 编码输入和目标
        input_encodings = self.tokenizer(
            prompts, 
            truncation=True, 
            padding=True, 
            max_length=self.max_length//2,
            return_tensors="pt"
        )
        
        target_encodings = self.tokenizer(
            responses,
            truncation=True,
            padding=True,
            max_length=self.max_length//2,
            return_tensors="pt"
        )
        
        # 合并输入和目标
        batch_input_ids = []
        batch_attention_masks = []
        batch_labels = []
        
        for i in range(len(prompts)):
            # 合并input和target
            input_ids = input_encodings['input_ids'][i].tolist()
            target_ids = target_encodings['input_ids'][i].tolist()
            
            combined_ids = input_ids + target_ids
            attention_mask = [1] * len(combined_ids)
            
            # 创建labels：input部分为-100，target部分为实际token
            labels = [-100] * len(input_ids) + target_ids
            
            # 截断到最大长度
            if len(combined_ids) > self.max_length:
                combined_ids = combined_ids[:self.max_length]
                attention_mask = attention_mask[:self.max_length]
                labels = labels[:self.max_length]
            
            batch_input_ids.append(combined_ids)
            batch_attention_masks.append(attention_mask)
            batch_labels.append(labels)
        
        # 转换为tensor
        max_len = max(len(ids) for ids in batch_input_ids)
        
        padded_input_ids = []
        padded_attention_masks = []
        padded_labels = []
        
        for i in range(len(batch_input_ids)):
            pad_len = max_len - len(batch_input_ids[i])
            
            # 右填充（Qwen3使用右填充）
            padded_input_ids.append(batch_input_ids[i] + [self.tokenizer.pad_token_id] * pad_len)
            padded_attention_masks.append(batch_attention_masks[i] + [0] * pad_len)
            padded_labels.append(batch_labels[i] + [-100] * pad_len)
        
        return {
            'input_ids': torch.tensor(padded_input_ids, device=self.model.device),
            'attention_mask': torch.tensor(padded_attention_masks, device=self.model.device),
            'labels': torch.tensor(padded_labels, device=self.model.device)
        }
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        gradient_accumulation_count = 0
        
        # 创建进度条
        training_type = "LoRA" if self.use_lora else "Full Fine-tuning"
        pbar = tqdm(range(0, len(self.train_data), self.batch_size), desc=f"Training Qwen3 ({training_type})")
        
        for i in pbar:
            batch_data = self.train_data[i:i+self.batch_size]
            batch = self.prepare_batch(batch_data)
            
            # 前向传播
            outputs = self.model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                labels=batch['labels']
            )
            
            loss = outputs.loss / self.gradient_accumulation_steps
            loss.backward()
            
            total_loss += loss.item()
            gradient_accumulation_count += 1
            
            # 梯度累积
            if gradient_accumulation_count % self.gradient_accumulation_steps == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                # 更新参数
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                # 更新进度条
                avg_loss = total_loss / (gradient_accumulation_count / self.gradient_accumulation_steps)
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'lr': f'{self.scheduler.get_last_lr()[0]:.2e}',
                    'type': training_type
                })
        
        return total_loss / len(pbar)
    
    def save_model(self):
        """保存模型"""
        logger.info(f"保存模型到: {self.output_dir}")
        os.makedirs(self.output_dir, exist_ok=True)
        
        if self.use_lora:
            # 保存LoRA适配器
            self.model.save_pretrained(self.output_dir)
            logger.info("✅ LoRA适配器已保存")
        else:
            # 保存完整模型
            self.model.save_pretrained(self.output_dir)
            logger.info("✅ 完整模型已保存")
        
        # 保存tokenizer
        self.tokenizer.save_pretrained(self.output_dir)

def main():
    # 配置
    model_path = "/home/eddy/model_storage/Qwen3-1.7B"
    data_path = "./data/alpaca_gpt4_data.json"
    output_dir = "./output/qwen3-gpt4-lora"
    max_samples = 1000  # 适中的样本数量
    
    # 检查模型路径
    if not os.path.exists(model_path):
        logger.error(f"❌ 模型路径不存在: {model_path}")
        logger.error("请先运行下载脚本: bash /home/eddy/model_storage/download_model_bash.sh")
        return
    
    # 创建输出目录
    os.makedirs("./data", exist_ok=True)
    
    # 下载数据
    download_gpt4_data(data_path)
    
    # 加载数据
    logger.info("正在加载和预处理数据...")
    with open(data_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    # 限制样本数量并格式化
    train_data = [format_instruction_qwen3(sample) for sample in raw_data[:max_samples]]
    logger.info(f"加载了 {len(train_data)} 个训练样本")
    
    # 加载tokenizer
    logger.info("正在加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side='right'  # Qwen3使用右填充
    )
    
    # 设置特殊token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    logger.info("正在加载Qwen3-1.7B模型...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    ).cuda()
    
    # 尝试配置LoRA
    use_lora = PEFT_AVAILABLE
    if PEFT_AVAILABLE:
        try:
            logger.info("正在配置LoRA...")
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=32,  # 适中的rank
                lora_alpha=64,
                lora_dropout=0.05,
                # Qwen3的注意力模块名称
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                bias="none",
                inference_mode=False
            )
            
            # 应用LoRA
            model = get_peft_model(model, lora_config)
            logger.info("✅ LoRA配置成功")
            
        except Exception as e:
            logger.warning(f"⚠️ LoRA配置失败: {e}")
            logger.info("🔄 切换到全量微调模式...")
            use_lora = False
    else:
        logger.info("🔄 PEFT不可用，使用全量微调...")
        # 解冻所有参数进行全量微调
        for param in model.parameters():
            param.requires_grad = True
    
    # 打印可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    logger.info(f"可训练参数: {trainable_params:,} / {all_params:,} ({100 * trainable_params / all_params:.2f}%)")
    
    # 创建训练器
    trainer = SimpleQwen3Trainer(model, tokenizer, train_data, output_dir, use_lora)
    
    # 开始训练
    training_mode = "LoRA" if use_lora else "全量微调"
    logger.info(f"🚀 开始训练Qwen3-1.7B ({training_mode})...")
    logger.info(f"📊 训练样本数: {len(train_data)}")
    logger.info(f"🔄 训练轮数: 1")
    logger.info(f"🎯 目标: 增强Qwen3的指令跟随能力")
    
    try:
        # 训练1个epoch
        avg_loss = trainer.train_epoch()
        logger.info(f"训练完成，平均损失: {avg_loss:.4f}")
        
        # 保存模型
        trainer.save_model()
        
        logger.info("🎉 Qwen3-1.7B SFT训练完成！")
        logger.info(f"模型已保存到: {output_dir}")
        logger.info(f"训练模式: {training_mode}")
        logger.info("现在可以使用以下命令测试训练后的模型：")
        logger.info("python src/chat_with_qwen3_sft.py")
        
    except Exception as e:
        logger.error(f"❌ 训练过程中出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()