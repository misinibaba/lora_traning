#!/usr/bin/env python3
"""
与SFT训练后的Qwen3-1.7B模型对话
支持LoRA适配器 + 性能监控
"""
import os
import time
import torch
import psutil
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Qwen3_SFT_Chat:
    def __init__(self, base_model_path: str, lora_path: str):
        """
        初始化SFT训练后的Qwen3模型
        
        Args:
            base_model_path: 基础模型路径
            lora_path: LoRA适配器路径
        """
        self.base_model_path = base_model_path
        self.lora_path = lora_path
        self.history = []
        
        logger.info("🚀 正在初始化Qwen3 SFT模型...")
        self._load_model()
    
    def _get_memory_info(self):
        """获取内存使用信息"""
        process = psutil.Process()
        memory_gb = process.memory_info().rss / 1024 / 1024 / 1024
        
        gpu_memory = 0
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024 / 1024
        
        return memory_gb, gpu_memory
    
    def _load_model(self):
        """加载模型和tokenizer"""
        try:
            # 加载tokenizer
            logger.info("📝 正在加载tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.base_model_path,
                trust_remote_code=True,
                padding_side='right'
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # 记录初始内存
            initial_memory, initial_gpu = self._get_memory_info()
            
            # 加载基础模型
            logger.info("🔧 正在加载Qwen3-1.7B基础模型...")
            load_start = time.time()
            
            self.base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                device_map="auto"
            )
            
            load_time = time.time() - load_start
            logger.info(f"✅ 基础模型加载成功 ({load_time:.2f}秒)")
            
            # 加载LoRA适配器
            if os.path.exists(self.lora_path):
                logger.info(f"🎯 正在加载LoRA适配器...")
                adapter_start = time.time()
                self.model = PeftModel.from_pretrained(
                    self.base_model, 
                    self.lora_path
                )
                adapter_time = time.time() - adapter_start
                logger.info(f"✅ LoRA适配器加载成功 ({adapter_time:.2f}秒)")
            else:
                logger.warning(f"⚠️ LoRA路径不存在: {self.lora_path}")
                logger.info("使用原始模型（无SFT）")
                self.model = self.base_model
            
            # 设置为推理模式
            self.model.eval()
            
            # 显示最终内存使用
            final_memory, final_gpu = self._get_memory_info()
            memory_used = final_memory - initial_memory
            gpu_used = final_gpu - initial_gpu
            
            logger.info(f"🎉 模型加载完成！")
            logger.info(f"   运行模式: FP16")
            logger.info(f"   内存占用: {memory_used:.2f}GB")
            logger.info(f"   GPU显存: {gpu_used:.2f}GB")
            
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
            raise
    
    def chat(self, query: str, mode: str = "context") -> dict:
        """
        与模型对话，返回详细信息
        
        Args:
            query: 用户输入
            mode: 对话模式 ("single": 单轮, "context": 多轮)
        
        Returns:
            包含回复和性能信息的字典
        """
        start_time = time.time()
        
        try:
            if mode == "single":
                # 单轮对话，不使用历史
                current_history = []
            else:
                # 多轮对话，使用历史（限制长度）
                current_history = self.history[-4:] if len(self.history) > 4 else self.history
            
            # 构建Qwen3格式的提示
            prompt = self._build_qwen3_prompt(query, current_history)
            
            # 记录tokenize开始时间
            tokenize_start = time.time()
            
            # Tokenize输入
            inputs = self.tokenizer(
                prompt, 
                return_tensors="pt",
                truncation=True,
                max_length=1500
            )
            
            # 移动到GPU
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            tokenize_time = time.time() - tokenize_start
            
            # 记录生成开始时间
            generate_start = time.time()
            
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
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True
                )
            
            generate_time = time.time() - generate_start
            
            # 记录解码开始时间
            decode_start = time.time()
            
            # 解码输出
            input_length = inputs['input_ids'].shape[1]
            generated_tokens = outputs[0][input_length:]
            response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            # 清理Qwen3特殊标记
            response = response.replace("<|im_end|>", "").strip()
            
            decode_time = time.time() - decode_start
            total_time = time.time() - start_time
            
            # 更新历史（仅在context模式下）
            if mode == "context":
                self.history.append({"role": "user", "content": query})
                self.history.append({"role": "assistant", "content": response})
            
            # 计算token统计
            input_tokens = inputs['input_ids'].shape[1]
            output_tokens = len(generated_tokens)
            tokens_per_second = output_tokens / generate_time if generate_time > 0 else 0
            
            # 获取当前内存使用
            current_memory, current_gpu = self._get_memory_info()
            
            return {
                'response': response,
                'total_time': total_time,
                'tokenize_time': tokenize_time,
                'generate_time': generate_time,
                'decode_time': decode_time,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'tokens_per_second': tokens_per_second,
                'memory_gb': current_memory,
                'gpu_memory_gb': current_gpu,
                'model_name': 'Qwen3-1.7B'
            }
            
        except Exception as e:
            error_time = time.time() - start_time
            logger.error(f"生成回复时出错: {e}")
            return {
                'response': "抱歉，我在思考时遇到了一些麻烦。",
                'total_time': error_time,
                'error': str(e),
                'model_name': 'Qwen3-1.7B'
            }
    
    def _build_qwen3_prompt(self, query: str, history: list) -> str:
        """构建Qwen3格式的对话提示"""
        prompt_parts = ["<|im_start|>system\nYou are a helpful assistant.<|im_end|>"]
        
        # 添加历史对话
        for item in history:
            if item["role"] == "user":
                prompt_parts.append(f"<|im_start|>user\n{item['content']}<|im_end|>")
            else:
                prompt_parts.append(f"<|im_start|>assistant\n{item['content']}<|im_end|>")
        
        # 添加当前问题
        prompt_parts.append(f"<|im_start|>user\n{query}<|im_end|>")
        prompt_parts.append("<|im_start|>assistant\n")
        
        return "\n".join(prompt_parts)
    
    def clear_history(self):
        """清空对话历史"""
        self.history = []
        logger.info("🗑️ 对话历史已清空")
    
    def get_model_info(self) -> dict:
        """获取模型信息"""
        memory_gb, gpu_gb = self._get_memory_info()
        
        return {
            'model_name': 'Qwen3-1.7B',
            'mode': 'FP16 + LoRA',
            'memory_gb': memory_gb,
            'gpu_memory_gb': gpu_gb,
            'history_length': len(self.history)
        }

def format_performance_info(result: dict) -> str:
    """格式化性能信息显示"""
    lines = []
    
    # 基本信息
    lines.append(f"   🤖 {result.get('model_name', 'Qwen3-1.7B')}")
    
    # 时间信息
    lines.append(f"   ⏱️  总时间: {result['total_time']:.3f}秒")
    lines.append(f"   🔤 生成时间: {result['generate_time']:.3f}秒")
    
    if 'tokens_per_second' in result:
        lines.append(f"   🚀 生成速度: {result['tokens_per_second']:.1f} tokens/秒")
    
    # Token信息
    if 'input_tokens' in result and 'output_tokens' in result:
        lines.append(f"   📝 输入/输出: {result['input_tokens']}/{result['output_tokens']} tokens")
    
    # 内存信息
    if torch.cuda.is_available():
        lines.append(f"   💾 GPU显存: {result['gpu_memory_gb']:.2f}GB")
    
    return "\n".join(lines)

def main():
    # 配置路径
    base_model_path = "/home/eddy/model_storage/Qwen3-1.7B"
    lora_path = "./output/qwen3-gpt4-lora"
    
    # 检查路径
    if not os.path.exists(base_model_path):
        logger.error(f"❌ 基础模型路径不存在: {base_model_path}")
        logger.error("请先下载Qwen3模型: bash /home/eddy/model_storage/download_model_bash.sh")
        return
    
    if not os.path.exists(lora_path):
        logger.warning(f"⚠️ LoRA路径不存在: {lora_path}")
        logger.info("将使用原始模型（无SFT）")
        logger.info("要获得SFT效果，请先运行: python src/sft_training_qwen3.py")
    
    try:
        # 初始化聊天机器人
        chatbot = Qwen3_SFT_Chat(base_model_path, lora_path)
        
        print("\n" + "="*60)
        print("🤖 Qwen3-1.7B SFT模型对话系统")
        print("🚀 LoRA适配器 + 性能监控")
        print("="*60)
        
        # 显示模型信息
        model_info = chatbot.get_model_info()
        print(f"🔧 运行模式: {model_info['mode']}")
        print(f"💾 内存占用: {model_info['memory_gb']:.2f}GB")
        if torch.cuda.is_available():
            print(f"🎮 GPU显存: {model_info['gpu_memory_gb']:.2f}GB")
        
        print("\n💡 命令说明:")
        print("  - 输入 'quit' 或 'exit' 退出对话")
        print("  - 输入 'clear' 清空对话历史")
        print("  - 输入 'single' 切换到单轮模式")
        print("  - 输入 'context' 切换到多轮模式")
        print("  - 输入 'info' 显示模型信息")
        print("-"*60)
        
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
                
                elif user_input.lower() == 'info':
                    info = chatbot.get_model_info()
                    print(f"📊 模型信息:")
                    print(f"   模型: {info['model_name']}")
                    print(f"   模式: {info['mode']}")
                    print(f"   内存: {info['memory_gb']:.2f}GB")
                    print(f"   GPU显存: {info['gpu_memory_gb']:.2f}GB")
                    print(f"   历史长度: {info['history_length']}条")
                    continue
                
                elif not user_input:
                    continue
                
                # 生成回复
                result = chatbot.chat(user_input, mode)
                
                # 显示回复
                print(f"🤖 Qwen3: {result['response']}")
                
                # 显示性能信息
                print(f"📈 性能信息:")
                print(format_performance_info(result))
                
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