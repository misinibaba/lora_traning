#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化Transformers推理脚本 - 支持LoRA adapter加载
基于chat_with_topic_dpo_lora.py的方式，适配MiniCPM模型
"""

import torch
import time
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def patch_dynamic_cache():
    """修复DynamicCache兼容性问题"""
    try:
        from transformers.cache_utils import DynamicCache
        
        if not hasattr(DynamicCache, 'get_usable_length'):
            def get_usable_length(self, *args, **kwargs):
                return self.get_seq_length()
            DynamicCache.get_usable_length = get_usable_length
        
        if not hasattr(DynamicCache, 'seen_tokens'):
            def seen_tokens(self):
                return self.get_seq_length()
            DynamicCache.seen_tokens = property(seen_tokens)
        
        if not hasattr(DynamicCache, 'get_max_length'):
            def get_max_length(self):
                return self.max_seq_len if hasattr(self, 'max_seq_len') else 2048
            DynamicCache.get_max_length = get_max_length
            
        print("✅ DynamicCache兼容性修复已应用")
    except Exception as e:
        print(f"⚠️ DynamicCache修复失败: {e}")

# ========== 配置区域 ==========
# 基础模型路径 (必填)
BASE_MODEL_PATH = "/home/eddy/model_storage/MiniCPM-2B-sft-int4"

# LoRA adapter路径 (可选，如果不需要LoRA请设为None)
LORA_PATH = None
# LORA_PATH = "/home/eddy/python/pytorch-learn/llm-LoRA/models/MiniCPM-2B-sft-int4_dpo_lora_epoch_2"
# 例如: LORA_PATH = None  # 不使用LoRA

# 是否运行测试模式 (True=测试模式, False=交互模式)
TEST_MODE = False
# =============================

def load_model_and_tokenizer():
    """加载模型和分词器，支持LoRA"""
    # 应用DynamicCache修复
    patch_dynamic_cache()
    
    print("🚀 加载基础模型...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH, 
        torch_dtype=torch.float16, 
        trust_remote_code=True, 
        device_map="auto",
        use_cache=False  # 避免DynamicCache问题
    )
    
    if LORA_PATH and os.path.exists(LORA_PATH):
        print(f"🔧 加载LoRA adapter: {LORA_PATH}")
        model = PeftModel.from_pretrained(model, LORA_PATH)
        print("✅ LoRA adapter加载成功")
    elif LORA_PATH:
        print(f"⚠️ LoRA路径不存在: {LORA_PATH}")
        print("将使用基础模型进行推理")
    else:
        print("📝 使用基础模型进行推理")
    
    model.eval()
    return model, tokenizer

def build_minicpm_prompt(user_input):
    """构建MiniCPM的对话格式"""
    return f"<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"

def generate_response(model, tokenizer, user_input, debug_mode=False, max_new_tokens=1024):
    """生成模型回复"""
    try:
        # 清理输入文本
        if not isinstance(user_input, str):
            user_input = str(user_input)
        
        user_input = user_input.strip()
        if not user_input:
            return "请输入有效的问题。"
        
        # 构建MiniCPM对话格式
        prompt = build_minicpm_prompt(user_input)
        
        # 编码输入
        try:
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        except Exception as e:
            print(f"编码输入时出错: {e}")
            return "抱歉，输入格式有问题，请重新输入。"
        
        # 生成回复
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        # 解码完整输出
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        

        
        # 调试信息
        if debug_mode:
            print(f"Debug - Full response: {repr(full_response)}")
            print(f"Debug - Response length: {len(full_response)}")
        
        # 提取assistant回复 - 改进版本
        if "assistant" in full_response:
            # 找到最后一个assistant标记的位置
            last_assistant_pos = full_response.rfind("assistant")
            if last_assistant_pos != -1:
                # 提取assistant后面的内容
                response_part = full_response[last_assistant_pos + len("assistant"):].strip()
                # 移除结束标记
                response_part = response_part.replace("<|im_end|>", "").strip()
                if response_part:
                    return response_part
        
        # 如果无法解析，返回完整回复
        return full_response
        
    except Exception as e:
        print(f"生成回复时出现错误: {e}")
        return "抱歉，生成回复时出现错误，请重试。"

def chat_with_model():
    """与模型进行交互式对话"""
    print("正在加载模型，请稍候...")
    start_time = time.time()
    
    model, tokenizer = load_model_and_tokenizer()
    
    load_time = time.time() - start_time
    print(f"\n=== 模型加载完成，耗时: {load_time:.2f}秒 ===")
    print("现在可以与模型进行对话了！")
    print("输入 'quit' 或 'exit' 退出对话")
    print("输入 'debug' 切换调试模式（显示原始输出）")
    print("=" * 50)
    
    debug_mode = False
    
    while True:
        try:
            user_input = input("\n用户: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出']:
                print("再见！")
                break
            
            if user_input.lower() == 'debug':
                debug_mode = not debug_mode
                print(f"调试模式: {'开启' if debug_mode else '关闭'}")
                continue
            
            if not user_input:
                continue
            
            print("模型正在思考...")
            start_time = time.time()
            
            response = generate_response(model, tokenizer, user_input, debug_mode)
            
            generation_time = time.time() - start_time
            print(f"助手: {response}")
            print(f"⏱️ 生成时间: {generation_time:.2f}秒")
            
        except KeyboardInterrupt:
            print("\n\n对话被中断，再见！")
            break
        except Exception as e:
            print(f"生成回复时出现错误: {e}")

def test_model():
    """测试模型"""
    print("🧪 测试模式")
    print(f"📁 基础模型路径: {BASE_MODEL_PATH}")
    if LORA_PATH:
        print(f"🔧 LoRA路径: {LORA_PATH}")
    else:
        print("📝 不使用LoRA")
    
    print("\n正在加载模型...")
    model, tokenizer = load_model_and_tokenizer()
    
    # 测试问题
    test_questions = [
        "你好，请介绍一下你自己",
        "什么是人工智能？",
        "请写一首关于春天的诗"
    ]
    
    print("\n=== 开始测试 ===")
    for i, question in enumerate(test_questions, 1):
        print(f"\n测试 {i}: {question}")
        print("-" * 30)
        
        start_time = time.time()
        response = generate_response(model, tokenizer, question)
        generation_time = time.time() - start_time
        
        print(f"回复: {response}")
        print(f"生成时间: {generation_time:.2f}秒")
    
    print("\n=== 测试完成 ===")

def main():
    """主函数"""
    print("🚀 Transformers推理脚本 - 支持LoRA")
    print(f"📁 基础模型路径: {BASE_MODEL_PATH}")
    if LORA_PATH:
        print(f"🔧 LoRA路径: {LORA_PATH}")
    else:
        print("📝 不使用LoRA")
    print("=" * 50)
    
    if TEST_MODE:
        test_model()
    else:
        chat_with_model()

if __name__ == "__main__":
    main() 