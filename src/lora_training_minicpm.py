#!/usr/bin/env python3
"""
适用于MiniCPM-2B-sft-int4模型的LoRA训练脚本
修复DynamicCache兼容性问题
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

# 添加训练监控工具导入
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠️ wandb未安装，将使用本地监控")

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    from tqdm import tqdm

    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    print("⚠️ 绘图工具未安装，将跳过可视化")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DPO_DATA_PATH, ensure_dirs

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model


# 修复DynamicCache兼容性问题
def patch_dynamic_cache():
    """修复DynamicCache的兼容性问题"""
    try:
        from transformers.cache_utils import DynamicCache
        if not hasattr(DynamicCache, 'get_usable_length'):
            def get_usable_length(self):
                return self.get_seq_length()

            DynamicCache.get_usable_length = get_usable_length
        print("✅ DynamicCache兼容性修复已应用")
    except Exception as e:
        print(f"⚠️ DynamicCache修复失败: {e}")


class MiniCPMDPODataset(Dataset):
    def __init__(self, data, tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = item['prompt']
        chosen = item['chosen']
        rejected = item['rejected']

        # MiniCPM的对话格式
        chosen_full = f"<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{chosen}<|im_end|>"
        rejected_full = f"<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{rejected}<|im_end|>"

        chosen_enc = self.tokenizer(
            chosen_full,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        rejected_enc = self.tokenizer(
            rejected_full,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'chosen_input_ids': chosen_enc['input_ids'].squeeze(0),
            'chosen_attention_mask': chosen_enc['attention_mask'].squeeze(0),
            'rejected_input_ids': rejected_enc['input_ids'].squeeze(0),
            'rejected_attention_mask': rejected_enc['attention_mask'].squeeze(0),
            'prompt': prompt,
            'chosen': chosen,
            'rejected': rejected
        }


class MiniCPMDPOTrainer:
    def __init__(self):
        # 应用DynamicCache修复
        patch_dynamic_cache()

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        if torch.cuda.is_available():
            print(f"🎮 GPU: {torch.cuda.get_device_name()}")
            print(f"🎮 GPU总内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")

        # MiniCPM模型路径
        self.model_path = "/home/eddy/model_storage/MiniCPM-2B-sft-int4"

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 获取模型名称用于保存
        self.model_name = "MiniCPM-2B-sft-int4"
        print(f"📁 模型名称: {self.model_name}")

        # 加载模型 - 使用适合MiniCPM的配置
        print(f"正在加载{self.model_name}模型...")
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map='auto',
            trust_remote_code=True,
            # 添加额外的配置以避免兼容性问题
            use_cache=False  # 禁用缓存以避免DynamicCache问题
        )

        # LoRA配置 - 针对MiniCPM优化（减少参数以提高速度）
        self.lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,  # 减少rank以提高速度
            lora_alpha=16,  # 减少alpha
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # 只训练注意力层
            bias="none",
            inference_mode=False
        )

        print("正在应用LoRA适配器...")
        self.policy_model = get_peft_model(self.base_model, self.lora_config)

        # 打印可训练参数信息
        trainable_params = 0
        all_param = 0
        for _, param in self.policy_model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        print(f"可训练参数: {trainable_params:,} / {all_param:,} ({100 * trainable_params / all_param:.2f}%)")

        # 学习率配置 - 优化版本
        self.base_lr = 2e-4  # 稍微提高学习率
        self.warmup_steps = 50  # 减少预热步数
        self.total_steps = 0
        self.gradient_accumulation_steps = 2  # 添加梯度累积

        self.optimizer = torch.optim.AdamW(
            self.policy_model.parameters(),
            lr=self.base_lr,
            weight_decay=0.01
        )

        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=self._get_lr_lambda
        )

        # 早停配置
        self.early_stopping_patience = 3
        self.early_stopping_min_delta = 1e-6
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.early_stop = False

        self.scaler = torch.amp.GradScaler('cuda')
        self.beta = 0.5

        # 初始化训练监控
        self.init_training_monitoring()

        self._warmup_gpu()

    def init_training_monitoring(self):
        """初始化训练监控"""
        global WANDB_AVAILABLE

        self.training_metrics = {
            'losses': [],
            'epoch_losses': [],
            'learning_rates': [],
            'gpu_memory_usage': [],
            'training_times': []
        }

        # 初始化wandb
        if WANDB_AVAILABLE:
            try:
                wandb.init(
                    project="lora-dpo-training",
                    name=f"{self.model_name}-dpo-training",
                    config={
                        "model_name": self.model_name,
                        "lora_r": self.lora_config.r,
                        "lora_alpha": self.lora_config.lora_alpha,
                        "learning_rate": 2e-4,
                        "beta": self.beta,
                        "batch_size": 8,  # 增加批次大小以提高效率
                        "epochs": 10
                    }
                )
                print("✅ wandb监控已初始化")
            except Exception as e:
                print(f"⚠️ wandb初始化失败: {e}")
                WANDB_AVAILABLE = False

    def _get_lr_lambda(self, step):
        """学习率预热函数"""
        if step < self.warmup_steps:
            return float(step) / float(max(1, self.warmup_steps))
        else:
            return 1.0

    def _update_learning_rate(self):
        """更新学习率"""
        self.total_steps += 1
        self.scheduler.step()

        current_lr = self.optimizer.param_groups[0]['lr']
        self.training_metrics['learning_rates'].append(current_lr)

        if WANDB_AVAILABLE:
            try:
                wandb.log({"learning_rate": current_lr})
            except Exception as e:
                pass

    def check_early_stopping(self, current_loss):
        """检查是否需要早停"""
        if current_loss < self.best_loss - self.early_stopping_min_delta:
            self.best_loss = current_loss
            self.patience_counter = 0
            print(f"🎯 损失改善: {current_loss:.6f} (最佳: {self.best_loss:.6f})")
        else:
            self.patience_counter += 1
            print(
                f"⏳ 早停计数: {self.patience_counter}/{self.early_stopping_patience} (当前损失: {current_loss:.6f}, 最佳损失: {self.best_loss:.6f})")

        if self.patience_counter >= self.early_stopping_patience:
            self.early_stop = True
            print(f"🛑 触发早停! 连续 {self.early_stopping_patience} 个epoch没有显著改善")

        return self.early_stop

    def _warmup_gpu(self):
        print("🔥 预热GPU...")
        dummy_input = torch.randint(0, 1000, (1, 64)).to(self.device)
        with torch.amp.autocast('cuda'):
            for _ in range(5):
                _ = self.policy_model(dummy_input)
        torch.cuda.synchronize()
        print("✅ GPU预热完成")

    def load_data(self):
        with open(DPO_DATA_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"加载了 {len(data)} 个训练样本")
        return data

    def compute_log_probs_batch(self, input_ids, attention_mask):
        # 确保输入在正确设备上
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)

        with torch.amp.autocast('cuda'):
            # 使用use_cache=False避免DynamicCache问题
            outputs = self.policy_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False
            )
            logits = outputs.logits

        log_probs = F.log_softmax(logits, dim=-1)
        target_ids = input_ids[:, 1:]
        log_probs = log_probs[:, :-1, :]
        gathered_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

        return gathered_log_probs

    def train_step_batch(self, batch, step_idx):
        # 确保所有数据都在正确设备上
        chosen_input_ids = batch['chosen_input_ids'].to(self.device)
        chosen_attention_mask = batch['chosen_attention_mask'].to(self.device)
        rejected_input_ids = batch['rejected_input_ids'].to(self.device)
        rejected_attention_mask = batch['rejected_attention_mask'].to(self.device)

        try:
            # 计算chosen回答的对数概率
            chosen_log_probs = self.compute_log_probs_batch(chosen_input_ids, chosen_attention_mask)

            # 计算rejected回答的对数概率
            rejected_log_probs = self.compute_log_probs_batch(rejected_input_ids, rejected_attention_mask)

            # 计算总对数概率
            chosen_log_probs_sum = chosen_log_probs.sum(dim=-1)
            rejected_log_probs_sum = rejected_log_probs.sum(dim=-1)

            # 计算DPO损失
            logits = (chosen_log_probs_sum - rejected_log_probs_sum) / self.beta
            loss = -F.logsigmoid(logits).mean()

            # 缩放损失以进行梯度累积
            loss = loss / self.gradient_accumulation_steps

            # 反向传播
            self.scaler.scale(loss).backward()

            # 梯度累积
            if (step_idx + 1) % self.gradient_accumulation_steps == 0:
                # 梯度裁剪
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), max_norm=1.0)

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                # 更新学习率
                self._update_learning_rate()

            return loss.item() * self.gradient_accumulation_steps  # 返回原始损失值
        except Exception as e:
            print(f"训练步骤失败: {e}")
            return None

    def save_model(self, epoch: int):
        """保存模型"""
        save_path = f"models/{self.model_name}_dpo_lora_epoch_{epoch}"
        self.policy_model.save_pretrained(save_path)
        print(f"模型已保存到: {save_path}")

        # 保存训练指标
        if PLOTTING_AVAILABLE:
            self.save_training_curves(epoch)

    def log_metrics(self, loss, epoch, batch_idx, total_batches):
        """记录训练指标"""
        self.training_metrics['losses'].append(loss)

        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / 1024 ** 3
            self.training_metrics['gpu_memory_usage'].append(gpu_memory)

        if WANDB_AVAILABLE:
            try:
                wandb.log({
                    "loss": loss,
                    "epoch": epoch,
                    "batch": batch_idx,
                    "progress": batch_idx / total_batches,
                    "gpu_memory_gb": gpu_memory if torch.cuda.is_available() else 0
                })
            except Exception as e:
                print(f"⚠️ wandb记录失败: {e}")

    def save_training_curves(self, epoch):
        """保存训练曲线"""
        if not PLOTTING_AVAILABLE or len(self.training_metrics['losses']) == 0:
            return

        try:
            plt.style.use('seaborn-v0_8')
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            # 损失曲线
            axes[0, 0].plot(self.training_metrics['losses'])
            axes[0, 0].set_title('Training Loss')
            axes[0, 0].set_xlabel('Batch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].grid(True)

            # GPU内存使用
            if self.training_metrics['gpu_memory_usage']:
                axes[0, 1].plot(self.training_metrics['gpu_memory_usage'])
                axes[0, 1].set_title('GPU Memory Usage')
                axes[0, 1].set_xlabel('Batch')
                axes[0, 1].set_ylabel('Memory (GB)')
                axes[0, 1].grid(True)

            # 损失分布
            if len(self.training_metrics['losses']) > 10:
                axes[1, 0].hist(self.training_metrics['losses'], bins=20, alpha=0.7)
                axes[1, 0].set_title('Loss Distribution')
                axes[1, 0].set_xlabel('Loss')
                axes[1, 0].set_ylabel('Frequency')

            # 学习率曲线
            if self.training_metrics['learning_rates']:
                axes[1, 1].plot(self.training_metrics['learning_rates'])
                axes[1, 1].set_title('Learning Rate Schedule')
                axes[1, 1].set_xlabel('Batch')
                axes[1, 1].set_ylabel('Learning Rate')
                axes[1, 1].grid(True)
            else:
                if len(self.training_metrics['losses']) > 10:
                    window_size = min(50, len(self.training_metrics['losses']) // 10)
                    moving_avg = np.convolve(self.training_metrics['losses'],
                                             np.ones(window_size) / window_size, mode='valid')
                    axes[1, 1].plot(moving_avg, label=f'Moving Average (window={window_size})')
                    axes[1, 1].set_title('Moving Average Loss')
                    axes[1, 1].set_xlabel('Batch')
                    axes[1, 1].set_ylabel('Loss')
                    axes[1, 1].legend()
                    axes[1, 1].grid(True)

            plt.tight_layout()

            save_path = f"reports/{self.model_name}_training_curves_epoch_{epoch}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"📊 训练曲线已保存到: {save_path}")

        except Exception as e:
            print(f"⚠️ 保存训练曲线失败: {e}")

    def generate_training_report(self, total_time, epoch_times):
        """生成训练报告"""
        report_path = f"reports/{self.model_name}_training_report.txt"

        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f"=== {self.model_name} DPO训练报告 ===\n\n")
                f.write(f"训练开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"总训练时间: {total_time:.2f}秒 ({total_time/60:.2f}分钟)\n")
                f.write(f"平均每轮时间: {sum(epoch_times)/len(epoch_times):.2f}秒\n\n")

                f.write("训练参数:\n")
                f.write(f"  - 模型: {self.model_name}\n")
                f.write(f"  - LoRA rank: {self.lora_config.r}\n")
                f.write(f"  - LoRA alpha: {self.lora_config.lora_alpha}\n")
                f.write(f"  - 基础学习率: {self.base_lr}\n")
                f.write(f"  - 预热步数: {self.warmup_steps}\n")
                f.write(f"  - Beta: {self.beta}\n")
                f.write(f"  - 批次大小: 4\n\n")

                f.write("训练统计:\n")
                if self.training_metrics['losses']:
                    f.write(f"  - 总批次数: {len(self.training_metrics['losses'])}\n")
                    f.write(f"  - 平均损失: {np.mean(self.training_metrics['losses']):.6f}\n")
                    f.write(f"  - 最小损失: {np.min(self.training_metrics['losses']):.6f}\n")
                    f.write(f"  - 最大损失: {np.max(self.training_metrics['losses']):.6f}\n")

                f.write("\n各轮次训练时间:\n")
                for i, epoch_time in enumerate(epoch_times):
                    f.write(f"  Epoch {i+1}: {epoch_time:.2f}秒\n")

            print(f"📄 训练报告已保存到: {report_path}")

        except Exception as e:
            print(f"⚠️ 生成训练报告失败: {e}")


def collate_fn_minicpm(batch):
    """自定义collate函数 - MiniCPM版本"""
    # 找到最大长度
    max_chosen_len = max(item['chosen_input_ids'].shape[0] for item in batch)
    max_rejected_len = max(item['rejected_input_ids'].shape[0] for item in batch)

    # 填充到相同长度
    padded_batch = []
    for item in batch:
        # 填充chosen
        chosen_pad_len = max_chosen_len - item['chosen_input_ids'].shape[0]
        chosen_input_ids = torch.cat([item['chosen_input_ids'], torch.zeros(chosen_pad_len, dtype=torch.long)])
        chosen_attention_mask = torch.cat([item['chosen_attention_mask'], torch.zeros(chosen_pad_len, dtype=torch.long)])

        # 填充rejected
        rejected_pad_len = max_rejected_len - item['rejected_input_ids'].shape[0]
        rejected_input_ids = torch.cat([item['rejected_input_ids'], torch.zeros(rejected_pad_len, dtype=torch.long)])
        rejected_attention_mask = torch.cat([item['rejected_attention_mask'], torch.zeros(rejected_pad_len, dtype=torch.long)])

        padded_batch.append({
            'chosen_input_ids': chosen_input_ids,
            'chosen_attention_mask': chosen_attention_mask,
            'rejected_input_ids': rejected_input_ids,
            'rejected_attention_mask': rejected_attention_mask,
            'prompt': item['prompt'],
            'chosen': item['chosen'],
            'rejected': item['rejected']
        })

    # 堆叠tensor
    return {
        'chosen_input_ids': torch.stack([item['chosen_input_ids'] for item in padded_batch]),
        'chosen_attention_mask': torch.stack([item['chosen_attention_mask'] for item in padded_batch]),
        'rejected_input_ids': torch.stack([item['rejected_input_ids'] for item in padded_batch]),
        'rejected_attention_mask': torch.stack([item['rejected_attention_mask'] for item in padded_batch]),
        'prompt': [item['prompt'] for item in padded_batch],
        'chosen': [item['chosen'] for item in padded_batch],
        'rejected': [item['rejected'] for item in padded_batch]
    }


def train_minicpm_dpo():
    """MiniCPM DPO训练主函数"""
    print("🚀 开始MiniCPM DPO训练...")

    # 记录总训练开始时间
    total_start_time = time.time()

    # 确保目录存在
    ensure_dirs()

    trainer = MiniCPMDPOTrainer()
    data = trainer.load_data()
    dataset = MiniCPMDPODataset(data, trainer.tokenizer)

    # 使用优化的批次大小
    dataloader = DataLoader(
        dataset,
        batch_size=8,  # 增加批次大小以提高效率
        shuffle=True,
        collate_fn=collate_fn_minicpm,
        num_workers=0,
        pin_memory=True
    )

    num_epochs = 10
    save_interval = 2

    print(f"📊 训练参数:")
    print(f"  - 总轮次: {num_epochs}")
    print(f"  - 批次大小: 8")
    print(f"  - 梯度累积步数: {trainer.gradient_accumulation_steps}")
    print(f"  - 有效批次大小: {8 * trainer.gradient_accumulation_steps}")
    print(f"  - 基础学习率: {trainer.base_lr}")
    print(f"  - 预热步数: {trainer.warmup_steps}")
    print(f"  - Beta: {trainer.beta}")
    print(f"  - 早停耐心值: {trainer.early_stopping_patience}")
    print(f"  - 早停最小改善: {trainer.early_stopping_min_delta}")
    print(f"  - LoRA rank: 8")
    print(f"  - LoRA alpha: 16")
    print(f"  - 目标模块: q_proj, v_proj, k_proj, o_proj")

    # 记录每个epoch的时间
    epoch_times = []

    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")

        # 记录epoch开始时间
        epoch_start_time = time.time()

        total_loss = 0
        num_batches = 0
        successful_batches = 0

        # 使用进度条
        if PLOTTING_AVAILABLE:
            pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        else:
            pbar = dataloader

        for batch_idx, batch in enumerate(pbar):
            try:
                loss = trainer.train_step_batch(batch, batch_idx)
                if loss is not None:
                    total_loss += loss
                    successful_batches += 1

                    # 记录指标
                    trainer.log_metrics(loss, epoch + 1, batch_idx + 1, len(dataloader))

                    # 更新进度条
                    if PLOTTING_AVAILABLE:
                        pbar.set_postfix({
                            'loss': f'{loss:.6f}',
                            'avg_loss': f'{total_loss/successful_batches:.6f}',
                            'gpu_mem': f'{torch.cuda.memory_allocated()/1024**3:.2f}GB'
                        })

                num_batches += 1

                # 显示GPU使用情况
                if batch_idx % 10 == 0:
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

        # 早停检查
        if trainer.check_early_stopping(avg_loss):
            print(f"🛑 在第 {epoch + 1} 个epoch触发早停")
            break

        # 记录epoch指标
        if WANDB_AVAILABLE:
            try:
                wandb.log({
                    "epoch_avg_loss": avg_loss,
                    "epoch_time": epoch_time,
                    "successful_batches": successful_batches,
                    "total_batches": num_batches,
                    "best_loss": trainer.best_loss,
                    "patience_counter": trainer.patience_counter
                })
            except Exception as e:
                print(f"⚠️ wandb epoch记录失败: {e}")

        # 保存模型
        if (epoch + 1) % save_interval == 0:
            trainer.save_model(epoch + 1)

    # 计算总训练时间
    total_end_time = time.time()
    total_training_time = total_end_time - total_start_time

    # 最终保存
    trainer.save_model(num_epochs)

    # 生成训练报告
    trainer.generate_training_report(total_training_time, epoch_times)

    # 打印训练时间统计
    print(f"\n🎉 {trainer.model_name}模型DPO训练完成！")
    print("\n📊 训练时间统计:")
    print(f"⏱️  总训练时间: {total_training_time:.2f}秒 ({total_training_time/60:.2f}分钟)")
    print(f"⏱️  平均每轮时间: {sum(epoch_times)/len(epoch_times):.2f}秒")
    print(f"⏱️  最快轮次: {min(epoch_times):.2f}秒 (Epoch {epoch_times.index(min(epoch_times))+1})")
    print(f"⏱️  最慢轮次: {max(epoch_times):.2f}秒 (Epoch {epoch_times.index(max(epoch_times))+1})")

    # 关闭wandb
    if WANDB_AVAILABLE:
        try:
            wandb.finish()
            print("✅ wandb监控已关闭")
        except Exception as e:
            print(f"⚠️ wandb关闭失败: {e}")

    print(f"📄 训练报告已保存到: reports/{trainer.model_name}_training_report.txt")


if __name__ == "__main__":
    train_minicpm_dpo()
