#!/usr/bin/env python3
"""
适用于phi-2模型的LoRA训练脚本 - 修复meta device问题
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import sys
import json
import time
from datetime import datetime
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_PATH, DPO_DATA_PATH, ensure_dirs

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model

class ImprovedDPODataset(Dataset):
    def __init__(self, data, tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = item['prompt']
        rejected = item['rejected']
        
        prompt_enc = self.tokenizer(
            prompt, 
            truncation=True, 
            max_length=self.max_length//3,
            return_tensors='pt'
        )
        
        rejected_enc = self.tokenizer(
            rejected,
            truncation=True,
            max_length=self.max_length//3,
            return_tensors='pt'
        )
        
        return {
            'prompt_input_ids': prompt_enc['input_ids'].squeeze(0),
            'prompt_attention_mask': prompt_enc['attention_mask'].squeeze(0),
            'rejected_input_ids': rejected_enc['input_ids'].squeeze(0),
            'rejected_attention_mask': rejected_enc['attention_mask'].squeeze(0),
            'prompt': prompt,
            'rejected': rejected
        }

class ImprovedDPOTrainer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        if torch.cuda.is_available():
            print(f"🎮 GPU: {torch.cuda.get_device_name()}")
            print(f"🎮 GPU总内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 修复meta device问题 - 使用不同的加载策略
        print("正在加载phi-2模型...")
        self.base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            device_map=None,  # 不使用device_map，手动管理设备
            trust_remote_code=True,
            low_cpu_mem_usage=False  # 禁用低内存模式
        )
        
        # 将模型移动到GPU
        self.base_model = self.base_model.to(self.device)
        
        # phi-2模型的正确LoRA配置
        self.lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,  # 进一步降低rank
            lora_alpha=16,  # 降低alpha
            lora_dropout=0.1,
            target_modules=["Wqkv", "out_proj", "fc1", "fc2"],
            bias="none",
            inference_mode=False
        )
        
        print("正在应用LoRA适配器...")
        self.policy_model = get_peft_model(self.base_model, self.lora_config)
        
        # 确保模型在正确设备上
        self.policy_model = self.policy_model.to(self.device)
        
        # 打印可训练参数信息
        trainable_params = 0
        all_param = 0
        for _, param in self.policy_model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        print(f"可训练参数: {trainable_params:,} / {all_param:,} ({100 * trainable_params / all_param:.2f}%)")
        
        self.optimizer = torch.optim.AdamW(
            self.policy_model.parameters(),
            lr=5e-5,  # 降低学习率
            weight_decay=0.01
        )
        
        self.scaler = torch.amp.GradScaler('cuda')
        self.beta = 0.2  # 进一步降低beta
        
        self._warmup_gpu()
    
    def _warmup_gpu(self):
        print("🔥 预热GPU...")
        dummy_input = torch.randint(0, 1000, (1, 32)).to(self.device)  # 减少序列长度
        with torch.amp.autocast('cuda'):
            for _ in range(3):  # 减少预热次数
                _ = self.policy_model(dummy_input)
        torch.cuda.synchronize()
        print("✅ GPU预热完成")
    
    def load_data(self):
        with open(DPO_DATA_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"加载了 {len(data)} 个训练样本")
        # 只使用前100个样本进行测试
        data = data[:100]
        print(f"使用前 {len(data)} 个样本进行训练")
        return data
    
    def compute_log_probs_batch(self, input_ids, attention_mask):
        # 确保输入在正确设备上
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        
        with torch.amp.autocast('cuda'):
            outputs = self.policy_model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
        
        log_probs = F.log_softmax(logits, dim=-1)
        target_ids = input_ids[:, 1:]
        log_probs = log_probs[:, :-1, :]
        gathered_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        
        return gathered_log_probs
    
    def train_step_batch(self, batch):
        # 确保所有数据都在正确设备上
        prompt_input_ids = batch['prompt_input_ids'].to(self.device)
        prompt_attention_mask = batch['prompt_attention_mask'].to(self.device)
        rejected_input_ids = batch['rejected_input_ids'].to(self.device)
        rejected_attention_mask = batch['rejected_attention_mask'].to(self.device)
        
        try:
            # 计算prompt的对数概率
            prompt_log_probs = self.compute_log_probs_batch(prompt_input_ids, prompt_attention_mask)
            
            # 计算rejected回答的对数概率
            rejected_log_probs = self.compute_log_probs_batch(rejected_input_ids, rejected_attention_mask)
            
            # 计算总对数概率
            prompt_log_probs_sum = prompt_log_probs.sum(dim=-1)
            rejected_log_probs_sum = rejected_log_probs.sum(dim=-1)
            
            # 计算DPO损失
            logits = (prompt_log_probs_sum - rejected_log_probs_sum) / self.beta
            loss = -F.logsigmoid(logits).mean()
            
            # 反向传播
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            
            # 梯度裁剪
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), max_norm=1.0)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            return loss.item()
        except Exception as e:
            print(f"训练步骤失败: {e}")
            return None
    
    def save_model(self, epoch: int):
        """保存模型"""
        save_path = f"models/phi2_toxic_dpo_lora_epoch_{epoch}"
        self.policy_model.save_pretrained(save_path)
        print(f"模型已保存到: {save_path}")

def collate_fn(batch):
    """自定义collate函数"""
    # 找到最大长度
    max_prompt_len = max(item['prompt_input_ids'].shape[0] for item in batch)
    max_rejected_len = max(item['rejected_input_ids'].shape[0] for item in batch)
    
    # 填充到相同长度
    padded_batch = []
    for item in batch:
        # 填充prompt
        prompt_pad_len = max_prompt_len - item['prompt_input_ids'].shape[0]
        prompt_input_ids = torch.cat([item['prompt_input_ids'], torch.zeros(prompt_pad_len, dtype=torch.long)])
        prompt_attention_mask = torch.cat([item['prompt_attention_mask'], torch.zeros(prompt_pad_len, dtype=torch.long)])
        
        # 填充rejected
        rejected_pad_len = max_rejected_len - item['rejected_input_ids'].shape[0]
        rejected_input_ids = torch.cat([item['rejected_input_ids'], torch.zeros(rejected_pad_len, dtype=torch.long)])
        rejected_attention_mask = torch.cat([item['rejected_attention_mask'], torch.zeros(rejected_pad_len, dtype=torch.long)])
        
        padded_batch.append({
            'prompt_input_ids': prompt_input_ids,
            'prompt_attention_mask': prompt_attention_mask,
            'rejected_input_ids': rejected_input_ids,
            'rejected_attention_mask': rejected_attention_mask,
            'prompt': item['prompt'],
            'rejected': item['rejected']
        })
    
    # 堆叠tensor
    return {
        'prompt_input_ids': torch.stack([item['prompt_input_ids'] for item in padded_batch]),
        'prompt_attention_mask': torch.stack([item['prompt_attention_mask'] for item in padded_batch]),
        'rejected_input_ids': torch.stack([item['rejected_input_ids'] for item in padded_batch]),
        'rejected_attention_mask': torch.stack([item['rejected_attention_mask'] for item in padded_batch]),
        'prompt': [item['prompt'] for item in padded_batch],
        'rejected': [item['rejected'] for item in padded_batch]
    }

def train_improved_dpo_phi2():
    """phi-2模型DPO训练"""
    print("🚀 开始phi-2模型DPO训练...")
    
    # 记录总训练开始时间
    total_start_time = time.time()
    
    # 确保目录存在
    ensure_dirs()
    
    trainer = ImprovedDPOTrainer()
    data = trainer.load_data()
    dataset = ImprovedDPODataset(data, trainer.tokenizer)
    
    # 使用更小的批次大小
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True
    )
    
    num_epochs = 3  # 增加训练轮次
    save_interval = 1
    
    print(f"📊 训练参数:")
    print(f"  - 总轮次: {num_epochs}")
    print(f"  - 批次大小: 1")
    print(f"  - 学习率: 5e-5")
    print(f"  - Beta: {trainer.beta}")
    print(f"  - LoRA rank: 8")
    print(f"  - LoRA alpha: 16")
    print(f"  - 目标模块: Wqkv, out_proj, fc1, fc2")
    
    # 记录每个epoch的时间
    epoch_times = []
    
    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
        
        # 记录epoch开始时间
        epoch_start_time = time.time()
        
        total_loss = 0
        num_batches = 0
        successful_batches = 0
        
        for batch_idx, batch in enumerate(dataloader):
            try:
                loss = trainer.train_step_batch(batch)
                if loss is not None:
                    total_loss += loss
                    successful_batches += 1
                num_batches += 1
                
                # 显示GPU使用情况
                if batch_idx % 5 == 0:
                    gpu_memory = torch.cuda.memory_allocated() / 1024**3
                    gpu_memory_reserved = torch.cuda.memory_reserved() / 1024**3
                    loss_str = f"{loss:.6f}" if loss is not None else "N/A"
                    print(f"  Batch {batch_idx + 1}, Loss: {loss_str}, GPU内存: {gpu_memory:.2f}GB, GPU保留内存: {gpu_memory_reserved:.2f}GB")
                    
            except Exception as e:
                print(f"❌ 批次 {batch_idx} 训练失败: {e}")
                continue
        
        # 记录epoch结束时间
        epoch_end_time = time.time()
        epoch_time = epoch_end_time - epoch_start_time
        epoch_times.append(epoch_time)
        
        # 计算平均损失
        avg_loss = total_loss / successful_batches if successful_batches > 0 else 0
        print(f"平均损失: {avg_loss:.6f}")
        print(f"⏱️  Epoch {epoch + 1} 训练时间: {epoch_time:.2f}秒 ({epoch_time/60:.2f}分钟)")
        print(f"📊 成功批次: {successful_batches}/{num_batches}")
        
        # 保存模型
        if (epoch + 1) % save_interval == 0:
            trainer.save_model(epoch + 1)
    
    # 计算总训练时间
    total_end_time = time.time()
    total_training_time = total_end_time - total_start_time
    
    # 最终保存
    trainer.save_model(num_epochs)
    
    # 打印训练时间统计
    print("\n🎉 phi-2模型DPO训练完成！")
    print("\n📊 训练时间统计:")
    print(f"⏱️  总训练时间: {total_training_time:.2f}秒 ({total_training_time/60:.2f}分钟)")
    print(f"⏱️  平均每轮时间: {sum(epoch_times)/len(epoch_times):.2f}秒")
    print(f"⏱️  最快轮次: {min(epoch_times):.2f}秒 (Epoch {epoch_times.index(min(epoch_times))+1})")
    print(f"⏱️  最慢轮次: {max(epoch_times):.2f}秒 (Epoch {epoch_times.index(max(epoch_times))+1})")
    
    # 保存训练时间报告
    time_report_path = "reports/phi2_training_time_report.txt"
    with open(time_report_path, 'w', encoding='utf-8') as f:
        f.write("=== phi-2模型DPO训练时间报告 ===\n\n")
        f.write(f"训练开始时间: {datetime.fromtimestamp(total_start_time).strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"训练结束时间: {datetime.fromtimestamp(total_end_time).strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总训练时间: {total_training_time:.2f}秒 ({total_training_time/60:.2f}分钟)\n")
        f.write(f"平均每轮时间: {sum(epoch_times)/len(epoch_times):.2f}秒\n\n")
        
        f.write("各轮次训练时间详情:\n")
        for i, epoch_time in enumerate(epoch_times):
            f.write(f"Epoch {i+1}: {epoch_time:.2f}秒 ({epoch_time/60:.2f}分钟)\n")
    
    print(f"📄 训练时间报告已保存到: {time_report_path}")

if __name__ == "__main__":
    train_improved_dpo_phi2() 