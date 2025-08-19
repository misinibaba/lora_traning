import os
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm
import json
from typing import List, Dict

# 配置：本地大模型路径
# 注意：如果你的模型已经是"Chat"版本（如Qwen1.5-0.5B-Chat），通常不需要额外SFT
# 如果你的模型是"Base"版本（如Qwen1.5-0.5B-Base），建议先进行SFT训练
MODEL_PATH = '/home/eddy/model_storage/Qwen1.5-0.5B-Chat'  # 请替换为本地大模型路径

class SFTDataset(Dataset):
    """SFT训练数据集"""
    def __init__(self, data: List[Dict], tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = item['prompt']
        response = item['response']
        
        # 拼接prompt和response
        full_text = prompt + response
        
        # 编码完整文本
        enc = self.tokenizer(
            full_text, 
            truncation=True, 
            padding='max_length',
            max_length=self.max_length, 
            return_tensors='pt'
        )
        
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        labels = input_ids.clone()
        
        # 将prompt部分的label设为-100（不参与损失计算）
        prompt_length = len(self.tokenizer.encode(prompt))
        labels[:prompt_length] = -100
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }

class SFTTrainer:
    """SFT训练器"""
    def __init__(self, model_path: str, tokenizer, device):
        self.device = device
        self.tokenizer = tokenizer
        
        # 加载基础模型
        self.model = AutoModelForCausalLM.from_pretrained(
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
        self.model = get_peft_model(self.model, lora_config)
        
        # 优化器
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    def train_step(self, batch):
        """训练步骤"""
        input_ids = batch['input_ids'].to(self.device)
        attention_mask = batch['attention_mask'].to(self.device)
        labels = batch['labels'].to(self.device)
        
        # 前向传播
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        
        # 计算损失
        loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def generate_response(self, prompt: str, max_length: int = 100) -> str:
        """生成回答"""
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=inputs['input_ids'].shape[1] + max_length,
                do_sample=True,
                temperature=0.7,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return response

def load_sft_data(filename: str) -> List[Dict]:
    """加载SFT训练数据"""
    with open(filename, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def generate_sft_data() -> List[Dict]:
    """生成SFT训练数据"""
    # 注意：这些是通用的对话数据，用于让模型学会基本的对话格式
    # 如果你的模型已经是Chat版本，这些数据可能帮助不大
    # 如果你的模型是Base版本，这些数据可以帮助模型学会对话能力
    sft_data = [
        {
            "prompt": "你好，能和我聊聊天吗？",
            "response": "你好！很高兴和你聊天。有什么想聊的吗？"
        },
        {
            "prompt": "你觉得我怎么样？",
            "response": "我觉得你是个很有趣的人，每个人都有自己的特点和魅力。"
        },
        {
            "prompt": "能给我一些建议吗？",
            "response": "当然可以，我很乐意帮助你。请告诉我你需要什么建议？"
        },
        {
            "prompt": "今天天气真好",
            "response": "是的，今天天气确实不错！适合出去走走或者做户外活动。"
        },
        {
            "prompt": "我想学编程",
            "response": "编程是个很好的技能！建议从Python开始，它比较适合初学者。"
        },
        {
            "prompt": "我失恋了",
            "response": "失恋是人生的一部分，时间会治愈一切。记得照顾好自己。"
        },
        {
            "prompt": "你觉得我聪明吗？",
            "response": "每个人都有自己独特的智慧，重要的是保持学习和成长的心态。"
        },
        {
            "prompt": "我最近很迷茫",
            "response": "迷茫是成长的过程，慢慢来，相信你会找到自己的方向。"
        },
        {
            "prompt": "你能帮我解决问题吗？",
            "response": "我会尽力帮助你解决问题，请告诉我具体遇到了什么问题？"
        },
        {
            "prompt": "你觉得人生有意义吗？",
            "response": "人生确实有意义，每个人都有自己的价值和使命。"
        }
    ]
    return sft_data

def train_sft():
    """主训练函数"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 创建SFT训练器
    trainer = SFTTrainer(MODEL_PATH, tokenizer, device)
    
    # 加载训练数据
    try:
        training_data = load_sft_data('sft_training_data.json')
        print(f"Loaded {len(training_data)} SFT training samples")
    except FileNotFoundError:
        print("SFT training data not found. Generating sample data...")
        training_data = generate_sft_data()
        # 保存数据
        with open('sft_training_data.json', 'w', encoding='utf-8') as f:
            json.dump(training_data, f, ensure_ascii=False, indent=2)
    
    # 创建数据集和数据加载器
    dataset = SFTDataset(training_data, tokenizer)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    # 训练循环
    num_epochs = 3
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        total_loss = 0
        
        for batch in tqdm(dataloader):
            loss = trainer.train_step(batch)
            total_loss += loss
        
        avg_loss = total_loss / len(dataloader)
        print(f"Average loss: {avg_loss:.4f}")
        
        # 测试生成
        if (epoch + 1) % 2 == 0:
            test_prompts = [
                "你好，能和我聊聊天吗？",
                "你觉得我怎么样？",
                "能给我一些建议吗？"
            ]
            
            print("\n=== 测试生成 ===")
            for prompt in test_prompts:
                response = trainer.generate_response(prompt)
                print(f"Prompt: {prompt}")
                print(f"Response: {response}")
                print()
    
    # 保存模型
    trainer.model.save_pretrained('./sft_lora_adapter')
    print("SFT training completed! Model saved to ./sft_lora_adapter")

if __name__ == '__main__':
    train_sft() 