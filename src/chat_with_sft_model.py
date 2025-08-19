#!/usr/bin/env python3
"""
与SFT训练后的ChatGLM3模型对话
支持加载LoRA适配器 + 4bit量化推理
"""
import os
import torch
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from peft import PeftModel
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ChatGLM3_SFT_4Bit:
    def __init__(self, base_model_path: str, lora_path: str):
        """
        初始化SFT训练后的ChatGLM3模型（4bit量化）
        
        Args:
            base_model_path: 基础模型路径
            lora_path: LoRA适配器路径
        """
        self.base_model_path = base_model_path
        self.lora_path = lora_path
        self.history = []
        
        logger.info("🚀 正在初始化ChatGLM3 SFT模型...")
        self._load_model()
    
    def _load_model(self):
        """加载模型和tokenizer"""
        try:
            # 加载tokenizer
            logger.info("📝 正在加载tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.base_model_path,
                trust_remote_code=True,
                padding_side='left'
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # 配置4bit量化
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
            
            # 尝试4bit量化加载
            logger.info("🔧 正在加载基础模型（4bit量化）...")
            try:
                self.base_model = AutoModel.from_pretrained(
                    self.base_model_path,
                    trust_remote_code=True,
                    quantization_config=bnb_config,
                    low_cpu_mem_usage=True
                    # 移除device_map参数，让bitsandbytes自动处理
                )
                logger.info("✅ 4bit量化加载成功")
                self.quantized = True
                
            except Exception as e:
                logger.warning(f"⚠️ 4bit量化失败: {e}")
                logger.info("🔄 降级到fp16加载...")
                
                self.base_model = AutoModel.from_pretrained(
                    self.base_model_path,
                    trust_remote_code=True,
                    torch_dtype=torch.float16,
                    low_cpu_mem_usage=True
                ).cuda()
                logger.info("✅ fp16加载成功")
                self.quantized = False
            
            # 加载LoRA适配器
            if os.path.exists(self.lora_path):
                logger.info(f"🎯 正在加载LoRA适配器: {self.lora_path}")
                self.model = PeftModel.from_pretrained(
                    self.base_model, 
                    self.lora_path
                )
                logger.info("✅ LoRA适配器加载成功")
            else:
                logger.warning(f"⚠️ LoRA路径不存在: {self.lora_path}")
                logger.info("使用原始模型（无LoRA）")
                self.model = self.base_model
            
            # 设置为推理模式
            self.model.eval()
            
            # 显示模型信息
            device_info = "4bit量化" if self.quantized else f"fp16 - {next(self.model.parameters()).device}"
            logger.info(f"🎉 模型加载完成！运行模式: {device_info}")
            
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
            raise
    
    def chat(self, query: str, mode: str = "context") -> str:
        """
        与模型对话
        
        Args:
            query: 用户输入
            mode: 对话模式 ("single": 单轮, "context": 多轮)
        
        Returns:
            模型回复
        """
        try:
            if mode == "single":
                # 单轮对话，不使用历史
                current_history = []
            else:
                # 多轮对话，使用历史（限制长度）
                current_history = self.history[-6:] if len(self.history) > 6 else self.history
            
            # 使用generate方法进行推理
            prompt = self._build_prompt(query, current_history)
            
            # Tokenize输入
            inputs = self.tokenizer(
                prompt, 
                return_tensors="pt",
                truncation=True,
                max_length=1500
            )
            
            # 移动到正确的设备
            if not self.quantized:
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            # 生成回复
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.8,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # 解码输出
            input_length = inputs['input_ids'].shape[1]
            generated_tokens = outputs[0][input_length:]
            response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            # 清理回复
            response = response.strip()
            
            # 更新历史（仅在context模式下）
            if mode == "context":
                self.history.append({"role": "user", "content": query})
                self.history.append({"role": "assistant", "content": response})
            
            return response
            
        except Exception as e:
            logger.error(f"生成回复时出错: {e}")
            import traceback
            traceback.print_exc()
            return "抱歉，我在思考时遇到了一些麻烦。"
    
    def _build_prompt(self, query: str, history: list) -> str:
        """构建对话提示"""
        prompt_parts = []
        
        # 添加系统提示
        prompt_parts.append("你是一个有用的AI助手。请根据用户的问题提供准确、有帮助的回答。")
        
        # 添加历史对话
        for item in history:
            if item["role"] == "user":
                prompt_parts.append(f"用户: {item['content']}")
            else:
                prompt_parts.append(f"助手: {item['content']}")
        
        # 添加当前问题
        prompt_parts.append(f"用户: {query}")
        prompt_parts.append("助手: ")
        
        return "\n".join(prompt_parts)
    
    def clear_history(self):
        """清空对话历史"""
        self.history = []
        logger.info("🗑️ 对话历史已清空")
    
    def save_history(self, filepath: str):
        """保存对话历史"""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)
        logger.info(f"💾 对话历史已保存到: {filepath}")

def main():
    # 配置路径
    base_model_path = "/home/eddy/model_storage/chatglm3-6b-base"
    lora_path = "./output/chatglm3-gpt4-lora"  # SFT训练输出的LoRA适配器
    
    # 检查路径
    if not os.path.exists(base_model_path):
        logger.error(f"❌ 基础模型路径不存在: {base_model_path}")
        return
    
    if not os.path.exists(lora_path):
        logger.warning(f"⚠️ LoRA路径不存在: {lora_path}")
        logger.info("将使用原始模型（无SFT）")
    
    try:
        # 初始化聊天机器人
        chatbot = ChatGLM3_SFT_4Bit(base_model_path, lora_path)
        
        print("\n" + "="*50)
        print("🤖 ChatGLM3 SFT模型对话系统")
        print("📝 支持LoRA适配器 + 4bit量化")
        print("="*50)
        print("💡 命令说明:")
        print("  - 输入 'quit' 或 'exit' 退出对话")
        print("  - 输入 'clear' 清空对话历史")
        print("  - 输入 'single' 切换到单轮模式")
        print("  - 输入 'context' 切换到多轮模式")
        print("  - 输入 'save' 保存对话历史")
        print("-"*50)
        
        mode = "context"  # 默认多轮对话
        
        while True:
            try:
                user_input = input(f"\n👤 用户 [{mode}]: ").strip()
                
                if user_input.lower() in ['quit', 'exit', '退出']:
                    print("👋 再见！")
                    break
                
                elif user_input.lower() in ['clear', '清空']:
                    chatbot.clear_history()
                    print("✅ 对话历史已清空")
                    continue
                
                elif user_input.lower() == 'single':
                    mode = "single"
                    print("✅ 已切换到单轮对话模式")
                    continue
                
                elif user_input.lower() == 'context':
                    mode = "context"
                    print("✅ 已切换到多轮对话模式")
                    continue
                
                elif user_input.lower() == 'save':
                    chatbot.save_history("./chat_history.json")
                    continue
                
                elif not user_input:
                    continue
                
                # 生成回复
                response = chatbot.chat(user_input, mode)
                print(f"🤖 AI助手: {response}")
                
            except KeyboardInterrupt:
                print("\n👋 再见！")
                break
            except Exception as e:
                logger.error(f"对话过程中出错: {e}")
                continue
    
    except Exception as e:
        logger.error(f"程序初始化失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()