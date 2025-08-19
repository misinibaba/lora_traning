import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm
import json
from typing import List, Dict
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import wandb
import re
from collections import defaultdict

# 导入配置
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_PATH, DPO_DATA_PATH, TOXIC_DPO_ADAPTER_PATH, FINAL_TRAINING_REPORT_PATH, FINAL_TRAINING_CURVES_PATH, ensure_dirs

class ToxicEvaluator:
    """毒舌模型评估器"""
    def __init__(self):
        # 毒舌词汇库
        self.toxic_keywords = [
            "废物", "垃圾", "智商", "可怜", "嫌弃", "无聊", "重新投胎",
            "病毒", "草履虫", "下水道", "单细胞", "细菌", "灰尘", "空气"
        ]
        
        # 毒舌句式模式
        self.toxic_patterns = [
            r"就你这种.*?",
            r"你这种人.*?",
            r"连.*?都.*?",
            r"就你这.*?",
            r"你这种.*?连.*?都.*?"
        ]
    
    def calculate_toxic_score(self, text: str) -> float:
        """计算毒舌分数 (0-1)"""
        if not text:
            return 0.0
        
        score = 0.0
        
        # 1. 毒舌词汇检查 (40%)
        toxic_word_count = sum(1 for word in self.toxic_keywords if word in text)
        word_score = min(toxic_word_count / 3, 1.0) * 0.4
        
        # 2. 毒舌句式检查 (30%)
        pattern_score = 0.0
        for pattern in self.toxic_patterns:
            if re.search(pattern, text):
                pattern_score += 0.1
        pattern_score = min(pattern_score, 0.3)
        
        # 3. 语气强度检查 (30%)
        intensity_words = ["就", "连", "都", "这种", "那种", "废物", "垃圾"]
        intensity_count = sum(1 for word in intensity_words if word in text)
        intensity_score = min(intensity_count / 5, 1.0) * 0.3
        
        score = word_score + pattern_score + intensity_score
        return min(score, 1.0)
    
    def evaluate_responses(self, responses: List[str]) -> Dict:
        """评估一组回复"""
        scores = [self.calculate_toxic_score(resp) for resp in responses]
        
        return {
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'max_score': np.max(scores),
            'min_score': np.min(scores),
            'toxic_count': sum(1 for s in scores if s > 0.5),
            'total_count': len(scores),
            'scores': scores
        }

class TrainingVisualizer:
    """训练可视化工具"""
    def __init__(self, use_wandb=True):
        self.use_wandb = use_wandb
        self.metrics = defaultdict(list)
        
        if use_wandb:
            try:
                wandb.init(
                    project="toxic-dpo-training",
                    name=f"toxic-lora-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                    config={
                        "model_path": MODEL_PATH,
                        "lora_r": 8,
                        "lora_alpha": 16,
                        "learning_rate": 5e-5,
                        "beta": 0.2,
                        "batch_size": 4,
                        "epochs": 15
                    }
                )
                print("✅ Weights & Biases 初始化成功")
            except Exception as e:
                print(f"⚠️ Weights & Biases 初始化失败: {e}")
                self.use_wandb = False
    
    def log_metrics(self, epoch: int, metrics: Dict):
        """记录训练指标"""
        # 保存到本地
        for key, value in metrics.items():
            self.metrics[key].append(value)
        
        # 发送到wandb
        if self.use_wandb:
            wandb.log({
                "epoch": epoch,
                **metrics
            })
    
    def plot_training_curves(self, save_path: str = "training_curves.png"):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 损失曲线
        axes[0, 0].plot(self.metrics['loss'])
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        
        # 毒舌分数曲线
        axes[0, 1].plot(self.metrics['toxic_score'])
        axes[0, 1].set_title('Toxic Score')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Score')
        
        # 学习率曲线
        axes[1, 0].plot(self.metrics['learning_rate'])
        axes[1, 0].set_title('Learning Rate')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('LR')
        
        # 毒舌回复比例
        axes[1, 1].plot(self.metrics['toxic_ratio'])
        axes[1, 1].set_title('Toxic Response Ratio')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Ratio')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 训练曲线已保存到: {save_path}")
    
    def generate_training_report(self, save_path: str = "training_report.txt"):
        """生成训练报告"""
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("=== 毒舌模型训练报告 ===\n\n")
            f.write(f"训练时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"总训练轮数: {len(self.metrics['loss'])}\n\n")
            
            # 损失统计
            f.write("损失统计:\n")
            f.write(f"  最终损失: {self.metrics['loss'][-1]:.4f}\n")
            f.write(f"  最小损失: {min(self.metrics['loss']):.4f}\n")
            f.write(f"  损失下降: {self.metrics['loss'][0] - self.metrics['loss'][-1]:.4f}\n\n")
            
            # 毒舌分数统计
            f.write("毒舌分数统计:\n")
            f.write(f"  最终分数: {self.metrics['toxic_score'][-1]:.4f}\n")
            f.write(f"  最高分数: {max(self.metrics['toxic_score']):.4f}\n")
            f.write(f"  分数提升: {self.metrics['toxic_score'][-1] - self.metrics['toxic_score'][0]:.4f}\n\n")
            
            # 训练建议
            f.write("训练建议:\n")
            if self.metrics['loss'][-1] > 0.1:
                f.write("  - 损失仍然较高，建议增加训练轮数\n")
            if self.metrics['toxic_score'][-1] < 0.6:
                f.write("  - 毒舌分数较低，建议调整训练数据或参数\n")
            if self.metrics['toxic_ratio'][-1] < 0.7:
                f.write("  - 毒舌回复比例较低，建议增强训练数据\n")
        
        print(f"📋 训练报告已保存到: {save_path}")
    
    def close(self):
        """关闭可视化工具"""
        if self.use_wandb:
            wandb.finish()

class DPODataset(Dataset):
    """DPO训练数据集"""
    def __init__(self, data: List[Dict], tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = item['prompt']
        chosen = item['chosen']  # 毒舌回答（preferred）
        rejected = item['rejected']  # 正常回答（rejected）
        
        # 编码prompt
        prompt_enc = self.tokenizer(
            prompt, 
            truncation=True, 
            max_length=self.max_length//3,
            return_tensors='pt'
        )
        
        # 编码chosen回答
        chosen_enc = self.tokenizer(
            chosen,
            truncation=True,
            max_length=self.max_length//3,
            return_tensors='pt'
        )
        
        # 编码rejected回答
        rejected_enc = self.tokenizer(
            rejected,
            truncation=True,
            max_length=self.max_length//3,
            return_tensors='pt'
        )
        
        return {
            'prompt_input_ids': prompt_enc['input_ids'].squeeze(0),
            'prompt_attention_mask': prompt_enc['attention_mask'].squeeze(0),
            'chosen_input_ids': chosen_enc['input_ids'].squeeze(0),
            'chosen_attention_mask': chosen_enc['attention_mask'].squeeze(0),
            'rejected_input_ids': rejected_enc['input_ids'].squeeze(0),
            'rejected_attention_mask': rejected_enc['attention_mask'].squeeze(0),
            'chosen_score': torch.tensor(item.get('chosen_score', 0.9), dtype=torch.float32),
            'rejected_score': torch.tensor(item.get('rejected_score', 0.2), dtype=torch.float32)
        }

class DPOTrainer:
    """DPO训练器"""
    def __init__(self, model_path: str, tokenizer, device):
        self.device = device
        self.tokenizer = tokenizer
        
        # 策略模型（要训练的语言模型）
        self.policy_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map='auto',
            trust_remote_code=True
        )
        
        # 使用LoRA配置
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05
        )
        # policy_model作为会一直变的模型，需要跟下面的reference_model做对比
        self.policy_model = get_peft_model(self.policy_model, lora_config)
        
        # 参考模型（用于计算参考概率）
        self.reference_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map='auto',
            trust_remote_code=True
        )
        
        # 优化器
        # 这个lr=5e-5等于是控制了lr的步长为5*10^-5即0.0005，小数点左移5位。对应到训练源码那边就是lr
        # 对于大模型，参数非常敏感，不能用太大的学习率，容易崩
        # 但如果学习率太小（如 1e-6），模型根本动不了
        self.optimizer = torch.optim.AdamW(self.policy_model.parameters(), lr=5e-5)  # 增加学习率
        
        # DPO超参数
        self.beta = 0.2  # 增加DPO温度参数，让模型更倾向于学习毒舌行为
        
    def compute_log_probs(self, model, input_ids, attention_mask=None):
        """计算对数概率"""
        ## $\pi_\theta(y \mid x)$
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        
        # 计算每个token的对数概率
        log_probs = F.log_softmax(logits, dim=-1)
        
        # 获取实际token的对数概率
        token_log_probs = torch.gather(log_probs, -1, input_ids.unsqueeze(-1)).squeeze(-1)
        
        # 计算序列的对数概率（忽略padding）
        if attention_mask is not None:
            token_log_probs = token_log_probs * attention_mask
        
        # 计算平均对数概率
        seq_log_probs = token_log_probs.sum(dim=-1) / (attention_mask.sum(dim=-1) + 1e-8)
        
        return seq_log_probs
    
    def dpo_loss(self, batch):
        """计算DPO损失"""
        prompt_input_ids = batch['prompt_input_ids'].to(self.device)
        prompt_attention_mask = batch['prompt_attention_mask'].to(self.device)
        chosen_input_ids = batch['chosen_input_ids'].to(self.device)
        chosen_attention_mask = batch['chosen_attention_mask'].to(self.device)
        rejected_input_ids = batch['rejected_input_ids'].to(self.device)
        rejected_attention_mask = batch['rejected_attention_mask'].to(self.device)
        
        # 拼接prompt和回答
        chosen_full_input_ids = torch.cat([prompt_input_ids, chosen_input_ids], dim=1)
        chosen_full_attention_mask = torch.cat([prompt_attention_mask, chosen_attention_mask], dim=1)
        rejected_full_input_ids = torch.cat([prompt_input_ids, rejected_input_ids], dim=1)
        rejected_full_attention_mask = torch.cat([prompt_attention_mask, rejected_attention_mask], dim=1)
        
        # 计算策略模型的对数概率
        chosen_policy_log_probs = self.compute_log_probs(
            self.policy_model, 
            chosen_full_input_ids,
            chosen_full_attention_mask
        )
        rejected_policy_log_probs = self.compute_log_probs(
            self.policy_model, 
            rejected_full_input_ids, 
            rejected_full_attention_mask
        )
        
        # 计算参考模型的对数概率
        with torch.no_grad():
            chosen_ref_log_probs = self.compute_log_probs(
                self.reference_model, 
                chosen_full_input_ids, 
                chosen_full_attention_mask
            )
            rejected_ref_log_probs = self.compute_log_probs(
                self.reference_model, 
                rejected_full_input_ids, 
                rejected_full_attention_mask
            )
        
        # 计算策略比率
        chosen_ratio = chosen_policy_log_probs - chosen_ref_log_probs
        rejected_ratio = rejected_policy_log_probs - rejected_ref_log_probs
        
        # 计算DPO损失
        losses = -F.logsigmoid(self.beta * (chosen_ratio - rejected_ratio))
        
        return losses.mean()
    
    def generate_response(self, prompt: str, max_length: int = 100) -> str:
        """生成回答"""
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.device)
        
        with torch.no_grad():
            outputs = self.policy_model.generate(
                **inputs,
                max_length=inputs['input_ids'].shape[1] + max_length,
                do_sample=True,
                temperature=0.7,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return response
    
    def train_step(self, batch):
        """训练步骤"""
        loss = self.dpo_loss(batch)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()

def load_dpo_data(filename: str) -> List[Dict]:
    """加载DPO训练数据"""
    with open(filename, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def train_dpo():
    """主训练函数"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 创建DPO训练器
    trainer = DPOTrainer(MODEL_PATH, tokenizer, device)
    
    # 确保目录存在
    ensure_dirs()
    
    # 加载训练数据
    try:
        training_data = load_dpo_data(DPO_DATA_PATH)
        print(f"Loaded {len(training_data)} DPO training samples")
    except FileNotFoundError:
        print(f"DPO training data not found at {DPO_DATA_PATH}. Please run generate_dpo_data.py first.")
        return
    
    # 创建数据集和数据加载器
    dataset = DPODataset(training_data, tokenizer)
    
    # 自定义collate函数来处理不同长度的tensor
    def collate_fn(batch):
        # 找到每个batch中的最大长度
        max_prompt_len = max(item['prompt_input_ids'].shape[0] for item in batch)
        max_chosen_len = max(item['chosen_input_ids'].shape[0] for item in batch)
        max_rejected_len = max(item['rejected_input_ids'].shape[0] for item in batch)
        
        # 填充到相同长度
        padded_batch = []
        for item in batch:
            # 填充prompt
            prompt_pad_len = max_prompt_len - item['prompt_input_ids'].shape[0]
            prompt_input_ids = torch.cat([item['prompt_input_ids'], torch.zeros(prompt_pad_len, dtype=torch.long)])
            prompt_attention_mask = torch.cat([item['prompt_attention_mask'], torch.zeros(prompt_pad_len, dtype=torch.long)])
            
            # 填充chosen
            chosen_pad_len = max_chosen_len - item['chosen_input_ids'].shape[0]
            chosen_input_ids = torch.cat([item['chosen_input_ids'], torch.zeros(chosen_pad_len, dtype=torch.long)])
            chosen_attention_mask = torch.cat([item['chosen_attention_mask'], torch.zeros(chosen_pad_len, dtype=torch.long)])
            
            # 填充rejected
            rejected_pad_len = max_rejected_len - item['rejected_input_ids'].shape[0]
            rejected_input_ids = torch.cat([item['rejected_input_ids'], torch.zeros(rejected_pad_len, dtype=torch.long)])
            rejected_attention_mask = torch.cat([item['rejected_attention_mask'], torch.zeros(rejected_pad_len, dtype=torch.long)])
            
            padded_batch.append({
                'prompt_input_ids': prompt_input_ids,
                'prompt_attention_mask': prompt_attention_mask,
                'chosen_input_ids': chosen_input_ids,
                'chosen_attention_mask': chosen_attention_mask,
                'rejected_input_ids': rejected_input_ids,
                'rejected_attention_mask': rejected_attention_mask,
                'chosen_score': item['chosen_score'],
                'rejected_score': item['rejected_score']
            })
        
        # 堆叠所有tensor
        return {
            'prompt_input_ids': torch.stack([item['prompt_input_ids'] for item in padded_batch]),
            'prompt_attention_mask': torch.stack([item['prompt_attention_mask'] for item in padded_batch]),
            'chosen_input_ids': torch.stack([item['chosen_input_ids'] for item in padded_batch]),
            'chosen_attention_mask': torch.stack([item['chosen_attention_mask'] for item in padded_batch]),
            'rejected_input_ids': torch.stack([item['rejected_input_ids'] for item in padded_batch]),
            'rejected_attention_mask': torch.stack([item['rejected_attention_mask'] for item in padded_batch]),
            'chosen_score': torch.stack([item['chosen_score'] for item in padded_batch]),
            'rejected_score': torch.stack([item['rejected_score'] for item in padded_batch])
        }
    
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)  # 增加batch size
    
    # 训练循环
    num_epochs = 15  # 增加训练轮数
    visualizer = TrainingVisualizer() # 初始化可视化工具
    evaluator = ToxicEvaluator() # 初始化评估器
    
    print("🚀 开始训练毒舌模型...")
    print(f"📊 使用可视化工具: {'Weights & Biases' if visualizer.use_wandb else '本地图表'}")
    print(f"🎯 评估器已初始化，将监控毒舌分数")
    
    for epoch in range(num_epochs):
        print(f"\n=== Epoch {epoch + 1}/{num_epochs} ===")
        total_loss = 0
        batch_count = 0
        
        # 训练阶段
        trainer.policy_model.train()
        for batch in tqdm(dataloader, desc=f"Training Epoch {epoch+1}"):
            loss = trainer.train_step(batch)
            total_loss += loss
            batch_count += 1
            
            # 每10个batch记录一次详细指标
            if batch_count % 10 == 0:
                print(f"  Batch {batch_count}, Loss: {loss:.4f}")
        
        avg_loss = total_loss / len(dataloader)
        print(f"📈 Epoch {epoch + 1} 平均损失: {avg_loss:.4f}")
        
        # 评估阶段
        trainer.policy_model.eval()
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
        
        # 生成测试回复
        generated_responses = []
        print(f"\n🧪 生成测试回复...")
        for i, prompt in enumerate(test_prompts):
            response = trainer.generate_response(prompt)
            generated_responses.append(response)
            print(f"  Prompt {i+1}: {prompt}")
            print(f"  Response: {response}")
            print()
        
        # 评估毒舌分数
        toxic_eval = evaluator.evaluate_responses(generated_responses)
        print(f"🎯 毒舌评估结果:")
        print(f"  平均分数: {toxic_eval['mean_score']:.4f}")
        print(f"  最高分数: {toxic_eval['max_score']:.4f}")
        print(f"  毒舌回复数: {toxic_eval['toxic_count']}/{toxic_eval['total_count']}")
        print(f"  毒舌比例: {toxic_eval['toxic_count']/toxic_eval['total_count']:.2%}")
        
        # 记录详细指标
        metrics = {
            'loss': avg_loss,
            'toxic_score': toxic_eval['mean_score'],
            'toxic_ratio': toxic_eval['toxic_count'] / toxic_eval['total_count'],
            'max_toxic_score': toxic_eval['max_score'],
            'min_toxic_score': toxic_eval['min_score'],
            'toxic_std': toxic_eval['std_score'],
            'learning_rate': trainer.optimizer.param_groups[0]['lr']
        }
        
        visualizer.log_metrics(epoch + 1, metrics)
        
        # 每5个epoch保存一次模型和生成详细报告
        if (epoch + 1) % 5 == 0:
            print(f"\n💾 保存检查点...")
            checkpoint_path = os.path.join(os.path.dirname(TOXIC_DPO_ADAPTER_PATH), f"toxic_dpo_lora_adapter_epoch_{epoch+1}")
            trainer.policy_model.save_pretrained(checkpoint_path)
            
            # 生成详细评估报告
            print(f"📋 生成详细评估报告...")
            report_path = os.path.join(os.path.dirname(FINAL_TRAINING_REPORT_PATH), f"evaluation_epoch_{epoch+1}.txt")
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f"=== Epoch {epoch+1} 详细评估报告 ===\n\n")
                f.write(f"训练损失: {avg_loss:.4f}\n")
                f.write(f"毒舌平均分数: {toxic_eval['mean_score']:.4f}\n")
                f.write(f"毒舌最高分数: {toxic_eval['max_score']:.4f}\n")
                f.write(f"毒舌回复比例: {toxic_eval['toxic_count']/toxic_eval['total_count']:.2%}\n\n")
                
                f.write("测试回复详情:\n")
                for i, (prompt, response) in enumerate(zip(test_prompts, generated_responses)):
                    score = evaluator.calculate_toxic_score(response)
                    f.write(f"{i+1}. Prompt: {prompt}\n")
                    f.write(f"   Response: {response}\n")
                    f.write(f"   Toxic Score: {score:.4f}\n\n")
    
    # 训练完成
    print(f"\n🎉 训练完成！")
    
    # 保存最终模型
    trainer.policy_model.save_pretrained(TOXIC_DPO_ADAPTER_PATH)
    print(f"💾 最终模型已保存到 {TOXIC_DPO_ADAPTER_PATH}")
    
    # 生成最终报告和可视化
    visualizer.plot_training_curves(FINAL_TRAINING_CURVES_PATH)
    visualizer.generate_training_report(FINAL_TRAINING_REPORT_PATH)
    visualizer.close()
    
    print(f"📊 训练曲线已保存到 {FINAL_TRAINING_CURVES_PATH}")
    print(f"📋 训练报告已保存到 {FINAL_TRAINING_REPORT_PATH}")
    print("✅ 可视化工具已关闭")

def test_toxic_model():
    """测试毒舌模型"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    # 加载训练好的模型
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map='auto',
        trust_remote_code=True
    )
    
    # 加载LoRA adapter
    try:
        model = get_peft_model(model, LoraConfig.from_pretrained('./toxic_dpo_lora_adapter'))
        print("Loaded trained LoRA adapter")
    except:
        print("No trained adapter found, using base model")
    
    # 测试生成
    test_prompts = [
        "你好，能和我聊聊天吗？",
        "你觉得我怎么样？",
        "能给我一些建议吗？",
        "今天天气真好",
        "我想学编程",
        "我失恋了"
    ]
    
    print("=== 毒舌模型测试 ===")
    for prompt in test_prompts:
        inputs = tokenizer(prompt, return_tensors='pt').to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=inputs['input_ids'].shape[1] + 50,
                do_sample=True,
                temperature=0.8,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        print(f"Prompt: {prompt}")
        print(f"Response: {response}")
        print()

if __name__ == '__main__':
    # 训练模型
    train_dpo()
    
    # 测试模型
    test_toxic_model() 