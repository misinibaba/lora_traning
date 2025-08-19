#!/usr/bin/env python3
"""
使用 bitsandbytes 进行4位量化加载和运行 ChatGLM3-6B-Base 模型
修复版本：改进历史记录管理，避免回答混乱
"""
import os
import torch
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
import platform
import psutil
import GPUtil

def print_system_info():
    """打印系统和GPU信息"""
    print("\n" + "="*20 + " 系统信息 " + "="*20)
    print(f"操作系统: {platform.system()} {platform.version()}")
    print(f"Python版本: {platform.python_version()}")
    
    if torch.cuda.is_available():
        print(f"PyTorch版本: {torch.__version__}")
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            gpu = GPUtil.getGPUs()[i]
            print(f"\n--- GPU {i} ---")
            print(f"名称: {gpu.name}")
            print(f"显存总量: {gpu.memoryTotal:.0f} MB")
            print(f"驱动版本: {gpu.driver}")
    else:
        print("\n⚠️ 未检测到可用的GPU，此脚本需要在GPU环境下运行。")
    print("="*54 + "\n")


class ChatGLM3_4Bit:
    def __init__(self, model_id: str):
        """
        使用 bitsandbytes 4位量化初始化 ChatGLM3 模型。
        :param model_id: 模型路径或Hugging Face模型ID
        """
        if not torch.cuda.is_available():
            raise RuntimeError("此模型和脚本需要CUDA环境才能运行。")

        print(f"正在从本地路径 '{model_id}' 加载模型...")
        
        # 1. 配置 bitsandbytes 进行4位量化
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        
        # 2. 加载Tokenizer
        print("正在加载Tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True
        )

        # 3. 加载量化后的模型
        print("正在加载4位量化模型...")
        self.model = AutoModel.from_pretrained(
            model_id,
            trust_remote_code=True,
            quantization_config=quantization_config,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        )
        
        print("\n✅ 4位量化模型加载完成，已准备好对话！")

    def chat_single_turn(self, query: str, max_new_tokens=256, temperature=0.7):
        """
        单轮对话，不使用历史记录，避免混乱
        """
        try:
            # 构建简单的单轮prompt
            prompt = f"问题：{query}\n回答："
            
            # tokenize输入
            inputs = self.tokenizer(prompt, return_tensors="pt")
            input_ids = inputs.input_ids.to(self.model.device)
            attention_mask = inputs.attention_mask.to(self.model.device)
            
            # 生成响应
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.8,
                    repetition_penalty=1.1,  # 避免重复
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # 解码响应，只取新生成的部分
            new_tokens = outputs[0][input_ids.shape[1]:]
            response = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            
            # 清理响应文本
            if response.startswith("回答："):
                response = response[3:].strip()
            
            # 如果响应为空或太短，提供默认回复
            if not response or len(response.strip()) < 2:
                response = "我需要更多信息来回答您的问题。"
            
            return response
            
        except Exception as e:
            print(f"\n❌ 生成回复时出错: {e}")
            import traceback
            traceback.print_exc()
            return "抱歉，我在思考时遇到了一些麻烦。"

    def chat_with_context(self, query: str, history=None, max_new_tokens=256, temperature=0.7):
        """
        带上下文的对话，但限制历史长度
        """
        if history is None:
            history = []
        
        try:
            # 只保留最近1轮对话作为上下文，避免混乱
            context = ""
            if history:
                last_q, last_a = history[-1]
                context = f"上一轮对话：\n问：{last_q}\n答：{last_a}\n\n"
            
            # 构建当前prompt
            prompt = f"{context}当前问题：{query}\n回答："
            
            # tokenize输入
            inputs = self.tokenizer(prompt, return_tensors="pt")
            input_ids = inputs.input_ids.to(self.model.device)
            attention_mask = inputs.attention_mask.to(self.model.device)
            
            # 生成响应
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.8,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # 解码响应，只取新生成的部分
            new_tokens = outputs[0][input_ids.shape[1]:]
            response = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            
            # 清理响应文本
            if response.startswith("回答："):
                response = response[3:].strip()
            
            # 如果响应为空或太短，提供默认回复
            if not response or len(response.strip()) < 2:
                response = "我需要更多信息来回答您的问题。"
            
            # 更新历史记录，但限制长度
            history.append((query, response))
            if len(history) > 3:  # 最多保留3轮对话
                history = history[-3:]
            
            return response, history
            
        except Exception as e:
            print(f"\n❌ 生成回复时出错: {e}")
            import traceback
            traceback.print_exc()
            return "抱歉，我在思考时遇到了一些麻烦。", history

def main():
    print_system_info()
    
    # 将 model_id 指向你本地下载好的模型文件夹
    model_id = "/home/eddy/model_storage/chatglm3-6b-base"
    
    try:
        chatbot = ChatGLM3_4Bit(model_id)
        history = []
        use_history = True  # 是否使用历史记录
        
        print("\n=== ChatGLM3-6B-Base (4-bit 量化) 对话系统 ===")
        print("✅ 量化成功！现在可以高效对话了。")
        print("这是一个基于'基础'模型的版本，使用改进的生成接口。")
        print("输入 'quit' 或 'exit' 退出对话。")
        print("输入 'clear' 清空对话历史。")
        print("输入 'single' 切换到单轮对话模式（不使用历史）。")
        print("输入 'context' 切换到上下文对话模式（使用历史）。")
        print(f"当前模式: {'上下文模式' if use_history else '单轮模式'}")
        
        while True:
            query = input("\n👤 用户: ").strip()
            
            if not query:
                continue
                
            if query.lower() in ['quit', 'exit']:
                print("👋 感谢使用，再见！")
                break
            
            if query.lower() == 'clear':
                history = []
                print("🧹 对话历史已清空。")
                continue
            
            if query.lower() == 'single':
                use_history = False
                print("🔄 已切换到单轮对话模式")
                continue
                
            if query.lower() == 'context':
                use_history = True
                print("🔄 已切换到上下文对话模式")
                continue
            
            print("\n🤖 AI助手: ", end="", flush=True)
            
            if use_history:
                response, history = chatbot.chat_with_context(query, history)
            else:
                response = chatbot.chat_single_turn(query)
            
            print(response)
                
    except Exception as e:
        print(f"❌ 程序初始化失败: {e}")
        import traceback
        traceback.print_exc()
        print("\n请检查：")
        print("1. 模型本地路径是否正确。")
        print("2. 您是否已正确安装 'transformers', 'accelerate', 'bitsandbytes'。")
        print("3. 您的GPU驱动和CUDA环境是否配置正确。")

if __name__ == "__main__":
    main()